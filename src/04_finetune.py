"""Fine-tune a bi-encoder with a contrastive loss and in-batch negatives.

Training pairs: (one review of an instance, text of that instance's gold product).
Every epoch uses all 5 reviews of every training instance once. Each product appears
at most once per batch, so in-batch negatives are never the true product.
Validation: the held-out 10% of train_gold (same split as BM25 / dense), reviews are
embedded separately and averaged, exactly like src/03_dense.py.

Run on the GPU notebook:
  python src/04_finetune.py --smoke            # 1-2 min bug check on a tiny subset
  python src/04_finetune.py --epochs 3         # real run
  python src/04_finetune.py --hardneg --model outputs/<previous>_best --lr 1e-5 --epochs 2
      # continue from a trained model, adding mined hard negatives (see below)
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
p.add_argument("--hardneg", action="store_true")      # add one mined hard negative per example
p.add_argument("--hn_lo", type=int, default=3)        # use non-gold neighbours ranked hn_lo..hn_hi
p.add_argument("--hn_hi", type=int, default=32)       # (skip the top ones: may be near-duplicate listings)
args = p.parse_args()
set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
tag = f"ft_{args.model.rstrip('/').split('/')[-1]}_lr{args.lr}_ep{args.epochs}_bs{args.bs}"
if args.hardneg:
    tag += "_hn"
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


def mine_hard_negatives():
    """For every training instance: nearest non-gold products under the CURRENT model."""
    D = encode_all(docs)
    R = encode_all([r for x in tr for r in x["reviews"]])
    Q = F.normalize(R.view(len(tr), 5, -1).mean(1), dim=-1)
    id_idx = {i: k for k, i in enumerate(ids)}
    out = []
    for s in range(0, len(Q), 512):
        top = (Q[s:s + 512] @ D.T).topk(args.hn_hi + 1, dim=1).indices.cpu().tolist()
        for row, x in zip(top, tr[s:s + 512]):
            g = id_idx[x["item_id"]]
            out.append([j for j in row if j != g][args.hn_lo - 1:args.hn_hi])
    return out


# ---------------- training ----------------
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
warm = max(1, int(0.1 * total_steps))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm))))
rng = random.Random(SEED)
review_order = [rng.sample(range(5), 5) for _ in tr]   # per-instance review order

hn = None
if args.hardneg:
    t_m = time.time()
    hn = mine_hard_negatives()
    print(f"mined hard negatives for {len(hn)} instances in {(time.time() - t_m) / 60:.1f} min "
          f"(ranks {args.hn_lo}-{args.hn_hi} among non-gold)", flush=True)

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
            labels = torch.arange(len(batch), device=dev)
            if hn is None:
                logits = q @ d.T * args.scale
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            else:   # extra columns: one hard negative per example, plus all in-batch products
                n = embed([docs[rng.choice(hn[i])] for i in batch])
                logits = q @ torch.cat([d, n]).T * args.scale
                loss = (F.cross_entropy(logits, labels)
                        + F.cross_entropy((d @ q.T) * args.scale, labels)) / 2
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
