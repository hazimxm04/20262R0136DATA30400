"""Realistic (non-oracle) version of 10_category_oracle.py.

category_path is known for free for 40% of the catalog (any product that's a train_gold
answer -- this is a fixed catalog fact, true for train AND test, no leakage). The other 60%
of the catalog, and EVERY query (train_gold queries have it, but test queries never do), need
a predicted category. This script trains two small classifiers on top of the already fine-
tuned encoder's embeddings:
  1. catalog classifier: catalog-item embedding -> category_path, trained on the 20,000 known
     items, applied to the other 30,000 to backfill them.
  2. query classifier: query (mean-of-5-review) embedding -> category_path, trained on the
     18,000 "tr" split queries, evaluated honestly on the 2,000 held-out "val" queries (which
     the main encoder also never trained on).
Then re-runs the same boost-to-front re-ranking as 10_category_oracle.py, but using the
QUERY'S PREDICTED category (not ground truth) -- this is what you'd actually get on test.

  python src/11_category_classifier.py --model outputs/<best_model_dir>
"""
import argparse, os, time
import numpy as np
import torch, torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--lr", type=float, default=1e-3)
args = p.parse_args()
set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("outputs", exist_ok=True)
print("device:", dev)

cat = load_catalog()
ids = list(cat.keys()); id2idx = {i: n for n, i in enumerate(ids)}
fields = ("title", "store", "features", "description")
model = SentenceTransformer(args.model, device=dev)
model.max_seq_length = args.max_len
tag = args.model.rstrip("/").split("/")[-1]

# ---- catalog doc embeddings (reuse cache from 05_fusion.py/06_ltr.py if present) ----
doc_path = f"outputs/docs_{tag}_{args.max_len}.npy"
if os.path.exists(doc_path):
    D = np.load(doc_path).astype(np.float32)
    print("loaded cached catalog embeddings", doc_path)
else:
    dt = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
    D = model.encode(dt, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D.astype(np.float16))
D = torch.tensor(D, dtype=torch.float32, device=dev)

# ---- query (mean-of-5-review) embeddings for ALL 20,000 train_gold instances ----
train_all = load_instances("train_gold.json")
q_emb_path = f"outputs/queryemb_{tag}_trainall.npy"
if os.path.exists(q_emb_path):
    Q = np.load(q_emb_path).astype(np.float32)
    print("loaded cached query embeddings", q_emb_path)
else:
    t0 = time.time()
    texts = [r for t in train_all for r in t["reviews"]]
    E = model.encode(texts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    E = E.reshape(len(train_all), 5, -1).mean(axis=1)
    Q = E / np.linalg.norm(E, axis=1, keepdims=True)
    np.save(q_emb_path, Q.astype(np.float16))
    print(f"encoded {len(train_all)} query embeddings in {(time.time() - t0) / 60:.1f} min")
Q = torch.tensor(Q, dtype=torch.float32, device=dev)

# ---- category label space ----
cats = sorted({t["category_path"] for t in train_all})
cat2y = {c: i for i, c in enumerate(cats)}
print(f"{len(cats)} distinct category_path values seen in train_gold")

known_idx = np.array([id2idx[t["item_id"]] for t in train_all])         # catalog indices with known category
known_y = np.array([cat2y[t["category_path"]] for t in train_all])
query_y = known_y.copy()                                                 # same order as train_all / query embeds


def train_linear_probe(X, y, n_classes, dev_frac=0.1, tag=""):
    n = len(y)
    perm = np.random.RandomState(42).permutation(n)
    n_dev = int(n * dev_frac)
    dev_idx, tr_idx = perm[:n_dev], perm[n_dev:]
    Xtr, ytr = X[tr_idx], torch.tensor(y[tr_idx], device=dev)
    Xdv, ydv = X[dev_idx], torch.tensor(y[dev_idx], device=dev)
    head = torch.nn.Linear(X.shape[1], n_classes).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    for ep in range(args.epochs):
        head.train()
        perm2 = torch.randperm(len(tr_idx), device=dev)
        for s in range(0, len(perm2), 256):
            b = perm2[s:s + 256]
            logits = head(Xtr[b])
            loss = F.cross_entropy(logits, ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        acc_tr = (head(Xtr).argmax(1) == ytr).float().mean().item()
        acc_dv = (head(Xdv).argmax(1) == ydv).float().mean().item() if n_dev else float("nan")
    print(f"  [{tag}] linear probe: train acc {acc_tr:.3f}  held-out acc {acc_dv:.3f}  "
          f"(n={n}, {n_classes} classes, random baseline {1/n_classes:.3f})")
    return head


print("\n-- catalog classifier (item embedding -> category) --")
cat_head = train_linear_probe(D[known_idx], known_y, len(cats), tag="catalog")
with torch.no_grad():
    cat_pred_all = cat_head(D).argmax(1).cpu().numpy()      # predicted for EVERY catalog item
cat_label_full = cat_pred_all.copy()
cat_label_full[known_idx] = known_y                          # overwrite with ground truth where we have it

print("\n-- query classifier (review embedding -> category) --")
# honest split: same tr/val as the rest of the pipeline (query_y is already in train_all order)
tr_idx_q, val_idx_q = split_train_val(list(range(len(train_all))))   # indices, same seed/frac as elsewhere
tr_idx_q, val_idx_q = np.array(tr_idx_q), np.array(val_idx_q)
q_head = train_linear_probe(Q[tr_idx_q], query_y[tr_idx_q], len(cats), tag="query (tr only, eval=val)")
# honest held-out accuracy already printed above (dev split inside train_linear_probe uses tr_idx_q only,
# which double counts -- rerun a clean split check using the REAL val split explicitly):
with torch.no_grad():
    val_logits = q_head(Q[val_idx_q])
    val_pred = val_logits.argmax(1).cpu().numpy()
    val_acc = (val_pred == query_y[val_idx_q]).mean()
print(f"  query classifier accuracy on the TRUE held-out val split: {val_acc:.3f} "
      f"({len(cats)} classes, random baseline {1/len(cats):.3f})")

# ---- realistic (non-oracle) re-rank check on val, using outputs/ltr_cv_val.npz ----
d = np.load("outputs/ltr_cv_val.npz")
Cv, gold = d["cand"], d["gold"]
_, val_q = split_train_val(train_all)
check_gold = np.array([id2idx[q["item_id"]] for q in val_q])
assert (gold == check_gold).all(), "val split / npz mismatch -- rerun 06_ltr.py --mode val first"

nv = len(val_q)
base_top10 = (Cv[:, :10] == gold[:, None]).any(1).mean()
cur_ltr = (d["top"] == gold[:, None]).any(1).mean() if "top" in d else None
boosted_hit = np.zeros(nv, dtype=bool)
for i in range(nv):
    cand = Cv[i]
    match = cat_label_full[cand] == val_pred[i]              # PREDICTED query category, mix of true/predicted candidate category
    order = np.argsort(-match.astype(int), kind="stable")
    top10 = cand[order][:10]
    boosted_hit[i] = gold[i] in top10
r = boosted_hit.mean()

print(f"\nfused top-10 baseline (no category):        {base_top10:.4f}")
if cur_ltr is not None:
    print(f"current LTR reranker Recall@10:              {cur_ltr:.4f}")
print(f"REALISTIC category-boost Recall@10 (trained classifiers, no ground truth at query time): {r:.4f}")
print(f"(for reference, the ground-truth oracle ceiling from 10_category_oracle.py was 0.8225)")
