"""Cross-encoder reranker: scores each (reviews, product) pair by feeding BOTH through the
transformer together, so attention can match specific words (model numbers, exact phrases)
across the two texts -- something the bi-encoder's cosine score and LightGBM's summary
features cannot see directly.

Candidates: the same BM25+dense fused top-NC as 05_fusion.py/06_ltr.py (default NC=30, kept
small because each candidate costs its own forward pass here, unlike the bi-encoder).
Base model: all-MiniLM-L6-v2 (already verified), reused as AutoModel + a new linear head
(randomly initialised, trained from scratch here) -- not a different architecture, no new
model-compliance question.

  python src/09_cross_encoder.py --mode val    # trains on 80% of val queries, reports
                                                #   Recall@10 on the held-out 20% (honest)
  python src/09_cross_encoder.py --mode test   # trains on all 2,000 val queries, writes
                                                #   outputs/crossenc_submission.csv
"""
import argparse, contextlib, os, random, time
import numpy as np
import torch, torch.nn.functional as F
import bm25s, Stemmer
from transformers import AutoModel, AutoTokenizer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", default="outputs/ft_all-MiniLM-L6-v2_lr2e-05_ep6_bs128_best",
                help="starting point for the cross-encoder; default = our fine-tuned bi-encoder")
p.add_argument("--ncand", type=int, default=30, help="candidates per query (cost scales with this)")
p.add_argument("--alpha", type=float, default=0.8)
p.add_argument("--topk", type=int, default=300)
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--dev_frac", type=float, default=0.2, help="--mode val: held-out share for honest eval")
p.add_argument("--freeze", action="store_true",
                help="freeze the encoder, train only the linear head (fewer params, less noisy, "
                     "cheaper per step -- use a higher --lr, e.g. 1e-3, since the head starts random")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
os.makedirs("outputs", exist_ok=True)
print("device:", dev, flush=True)

cat = load_catalog()
ids = list(cat.keys()); id2idx = {i: n for n, i in enumerate(ids)}
N = len(ids); fields = ("title", "store", "features", "description")
K = min(args.topk, N); NC = min(args.ncand, N)
doc_texts = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
stemmer = Stemmer.Stemmer("english")
bm = bm25s.BM25(k1=3.0, b=1.0)
bm.index(bm25s.tokenize([" ".join(str(cat[i][f]) for f in fields) for i in ids], stopwords="en", stemmer=stemmer))

base = AutoModel.from_pretrained(args.model).to(dev)
tok = AutoTokenizer.from_pretrained(args.model)
head = torch.nn.Linear(base.config.hidden_size, 1).to(dev)
if args.freeze:
    for param in base.parameters():
        param.requires_grad_(False)
    base.eval()
    print("encoder frozen -- training only the linear head", flush=True)


@torch.no_grad()
def encode_docs_bi():
    out = []
    for s in range(0, len(doc_texts), 128):
        b = tok(doc_texts[s:s + 128], padding=True, truncation=True, max_length=args.max_len,
                return_tensors="pt").to(dev)
        h = base(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        out.append(F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).float(), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def candidates_for(queries, D):
    qtext = [" ".join(q["reviews"]) for q in queries]
    bi, bsv = bm.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    bi = torch.tensor(np.asarray(bi), device=dev); bsv = torch.tensor(np.asarray(bsv), device=dev)
    E = []
    for s in range(0, len(qtext), 128):
        b = tok(qtext[s:s + 128], padding=True, truncation=True, max_length=args.max_len,
                return_tensors="pt").to(dev)
        h = base(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        E.append(F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).float(), dim=-1))
    Q = torch.cat(E)
    cand = []
    for s in range(0, len(qtext), 256):
        S = Q[s:s + 256] @ D.T
        c = S.size(0); rows = torch.arange(c, device=dev).unsqueeze(1)
        v = S.topk(K, dim=1).values
        d_n = ((S - v[:, -1:]) / (v[:, :1] - v[:, -1:] + 1e-6)).clamp(min=0)
        b_raw = torch.zeros_like(S); b_raw[rows, bi[s:s + 256]] = bsv[s:s + 256]
        bn = (bsv[s:s + 256] - bsv[s:s + 256][:, -1:]) / (bsv[s:s + 256][:, :1] - bsv[s:s + 256][:, -1:] + 1e-6)
        b_n = torch.zeros_like(S); b_n[rows, bi[s:s + 256]] = bn
        fused = args.alpha * d_n + (1 - args.alpha) * b_n
        cand.append(fused.topk(NC, dim=1).indices.cpu().numpy())
    return np.concatenate(cand)


def score_pairs(q_text, cand_doc_text):
    b = tok(q_text, cand_doc_text, truncation=True, max_length=args.max_len, padding=True,
            return_tensors="pt").to(dev)
    with torch.no_grad() if args.freeze else contextlib.nullcontext():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            h = base(**b).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
    pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
    return head(pooled.float()).squeeze(-1)


def train_cross_encoder(train_q, train_cand, gold):
    params = list(head.parameters()) if args.freeze else list(base.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    n = len(train_q)
    has_gold = [i for i in range(n) if gold[i] in train_cand[i]]
    print(f"  {len(has_gold)}/{n} training queries have the gold product in their top {NC} candidates "
          f"(candidate recall@{NC})", flush=True)
    steps_per_epoch = len(has_gold)
    total_steps = steps_per_epoch * args.epochs
    rng = random.Random(SEED)
    t0, step = time.time(), 0
    for ep in range(1, args.epochs + 1):
        order = has_gold[:]; rng.shuffle(order)
        for i in order:
            if not args.freeze:
                base.train()
            head.train()
            cand = train_cand[i]
            pos = int(np.where(cand == gold[i])[0][0])
            q_text = [" ".join(train_q[i]["reviews"])] * NC
            d_text = [doc_texts[j] for j in cand]
            scores = score_pairs(q_text, d_text)
            loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([pos], device=dev))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); step += 1
            if step % 200 == 0:
                print(f"    epoch {ep} step {step}/{total_steps} loss {loss.item():.4f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)


@torch.no_grad()
def predict_top10(queries, cand):
    base.eval(); head.eval()
    out = []
    for i, q in enumerate(queries):
        q_text = [" ".join(q["reviews"])] * NC
        d_text = [doc_texts[j] for j in cand[i]]
        sc = score_pairs(q_text, d_text).cpu().numpy()
        out.append(cand[i][np.argsort(-sc)[:10]])
    return np.array(out)


print("encoding catalog with the bi-encoder (for candidate generation only)...", flush=True)
D = encode_docs_bi()
_, val_q = split_train_val(load_instances("train_gold.json"))
if args.smoke:
    val_q = val_q[:60]
gold = np.array([id2idx[q["item_id"]] for q in val_q])
cand = candidates_for(val_q, D)
print(f"candidate recall@{NC} over all {len(val_q)} val queries: {(cand == gold[:, None]).any(1).mean():.4f}")

if args.mode == "val":
    n = len(val_q)
    perm = np.random.RandomState(SEED).permutation(n)
    n_dev = int(n * args.dev_frac)
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    train_cross_encoder([val_q[i] for i in tr_idx], cand[tr_idx], gold[tr_idx])
    top10 = predict_top10([val_q[i] for i in dev_idx], cand[dev_idx])
    r = (top10 == gold[dev_idx][:, None]).any(1).mean()
    fused_base = (cand[dev_idx][:, :10] == gold[dev_idx][:, None]).any(1).mean()  # fused order, no rerank
    print(f"cross-encoder held-out Recall@10 ({len(dev_idx)} queries): {r:.4f}   "
          f"(fused order, no rerank, same candidates: {fused_base:.4f})")
    with open("outputs/results_log.csv", "a") as f:
        tag = "crossencoder_frozen" if args.freeze else "crossencoder"
        f.write(f"{tag},ncand={NC},epochs={args.epochs},dev_holdout,{r:.4f}\n")
else:
    train_cross_encoder(val_q, cand, gold)
    test_q = load_instances("test_queries.json")
    test_cand = candidates_for(test_q, D)
    top10 = predict_top10(test_q, test_cand)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top10)}
    write_submission(out, test_q, "outputs/crossenc_submission.csv")
    print("wrote outputs/crossenc_submission.csv")
