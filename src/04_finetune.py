"""Fine-tune a bi-encoder with a contrastive loss and in-batch negatives.

Training pairs: (one review of an instance, text of that instance's gold product).
Every epoch uses all 5 reviews of every training instance once. Each product appears
at most once per batch, so in-batch negatives are never the true product.
Validation: the held-out 10% of train_gold (same split as BM25 / dense), reviews are
embedded separately and averaged, exactly like src/03_dense.py.

Run on the GPU notebook:
  python src/04_finetune.py --smoke            # 1-2 min bug check on a tiny subset
  python src/04_finetune.py --epochs 3         # real run
Then make test predictions with the saved model:
  python src/03_dense.py --mode test --model outputs/<tag>_best
"""
import argparse, os, random, time
import numpy as np
import torch, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--scale", type=float, default=20.0)   # 1 / temperature
p.add_argument("--smoke", action="store_true")        # tiny run to catch bugs
args = p.parse_args()
set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
tag = f"ft_{args.model.rstrip('/').split('/')[-1]}_lr{args.lr}_ep{args.epochs}_bs{args.bs}"
if args.smoke:
    tag += "_smoke"
os.makedirs("outputs", exist_ok=True)
print("device:", dev, "| tag:", tag)

# ---------------- data ----------------
cat = load_catalog()
ids = list(cat.keys())
docs = [". ".join(str(cat[i][f]) for f in ("title", "store", "features", "description")
                  if str(cat[i][f]).strip()) for i in ids]
doc_of = dict(zip(ids, docs))
tr, val = split_train_val(load_instances("train_gold.json"))
if args.smoke:
    tr, val = tr[:512], val[:200]
    args.epochs = 1
bs = min(args.bs, len(tr))
steps_per_epoch = 5 * (len(tr) // bs)
total_steps = steps_per_epoch * args.epochs
print(f"train instances {len(tr)} | val {len(val)} | steps/epoch {steps_per_epoch}")

# ---------------- model ----------------
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model).to(dev)


def embed(texts):
    b = tok(texts, padding=True, truncation=True, max_length=args.max_len,
            return_tensors="pt").to(dev)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        h = model(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
    e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)   # mean pooling
    return F.normalize(e.float(), dim=-1)


@torch.no_grad()
def encode_all(texts, batch=256):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together
    out = torch.zeros(len(texts), model.config.hidden_size, device=dev)
    for s in range(0, len(texts), batch):
        idx = order[s:s + batch]
        out[torch.tensor(idx, device=dev)] = embed([texts[i] for i in idx])
    return out


def evaluate():
    D = encode_all(docs)
    R = encode_all([r for q in val for r in q["reviews"]])
    Q = F.normalize(R.view(len(val), 5, -1).mean(1), dim=-1)
    preds = []
    for s in range(0, len(Q), 1024):
        top = (Q[s:s + 1024] @ D.T).topk(10, dim=1).indices.cpu().tolist()
        preds += [[ids[j] for j in row] for row in top]
    return recall_at_k(preds, [q["item_id"] for q in val])


def log(line):
    with open("outputs/results_log.csv", "a") as f:
        f.write(line + "\n")


# ---------------- training ----------------
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
warm = max(1, int(0.1 * total_steps))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm))))
rng = random.Random(SEED)
review_order = [rng.sample(range(5), 5) for _ in tr]   # per-instance review order

base = evaluate()
print(f"before training: val Recall@10 {base:.4f}")
log(f"finetune,{tag},epoch0,val,{base:.4f}")
best, step, t0 = base, 0, time.time()

for ep in range(1, args.epochs + 1):
    for k in range(5):                                  # k-th review of every instance
        order = list(range(len(tr)))
        rng.shuffle(order)
        for s in range(len(tr) // bs):
            model.train()
            batch = order[s * bs:(s + 1) * bs]
            q_txt = [tr[i]["reviews"][review_order[i][k]] for i in batch]
            d_txt = [doc_of[tr[i]["item_id"]] for i in batch]
            q, d = embed(q_txt), embed(d_txt)
            logits = q @ d.T * args.scale
            labels = torch.arange(len(batch), device=dev)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"epoch {ep} step {step}/{total_steps} loss {loss.item():.4f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    r = evaluate()
    print(f"epoch {ep}: val Recall@10 {r:.4f}  (zero-shot was {base:.4f})", flush=True)
    log(f"finetune,{tag},epoch{ep},val,{r:.4f}")
    ck = f"outputs/{tag}/epoch{ep}"                     # checkpoint every epoch
    model.save_pretrained(ck)
    tok.save_pretrained(ck)
    if r > best:
        best = r
        model.save_pretrained(f"outputs/{tag}_best")
        tok.save_pretrained(f"outputs/{tag}_best")
        print("  new best saved to", f"outputs/{tag}_best", flush=True)

print(f"done. best val Recall@10 {best:.4f}. Total {(time.time() - t0) / 60:.1f} min")
