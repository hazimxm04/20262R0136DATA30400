"""Late fusion across the 5 reviews, instead of averaging their embeddings first.
The current pipeline embeds each review, mean-pools, renormalizes into one query vector --
mathematically identical in ranking to averaging the 5 cosine scores (renormalization only
rescales, it never changes the order). This script tries two genuinely different combinations:
  maxpool : score(item) = max over the 5 reviews of cosine(review, item)
            (one sharply-matching review can surface the right item even if the other 4 are vague)
  rrf     : reciprocal rank fusion over each review's own top-K ranking
            (robust to score-scale differences between reviews, purely rank-based)
Dense-only (no BM25), to isolate the effect cleanly against your existing dense baselines.
  python src/03c_latefusion.py --mode val  --model outputs/<best_model_dir> --method maxpool
  python src/03c_latefusion.py --mode val  --model outputs/<best_model_dir> --method rrf
  python src/03c_latefusion.py --mode test --model outputs/<best_model_dir> --method maxpool
"""
import argparse, os
import numpy as np, torch
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", required=True)
p.add_argument("--method", choices=["maxpool", "rrf"], default="maxpool")
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--topk", type=int, default=100, help="per-review candidate pool size, rrf only")
p.add_argument("--rrf_k", type=int, default=60)
args = p.parse_args()
set_seed()
os.makedirs("outputs", exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

cat = load_catalog()
ids = list(cat.keys())
n_docs = len(ids)
fields = ("title", "store", "features", "description")

model = SentenceTransformer(args.model, device=dev)
model.max_seq_length = args.max_len
tag = args.model.rstrip("/").split("/")[-1]

doc_path = f"outputs/docs_{tag}_{args.max_len}.npy"
if os.path.exists(doc_path):
    D = np.load(doc_path).astype(np.float32)
else:
    dtexts = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
    D = model.encode(dtexts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D.astype(np.float16))
D = torch.tensor(D, dtype=torch.float32, device=dev)

if args.mode == "val":
    _, queries = split_train_val(load_instances("train_gold.json"))
else:
    queries = load_instances("test_queries.json")

texts = [r for q in queries for r in q["reviews"]]
E = model.encode(texts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
E = torch.tensor(E, dtype=torch.float32, device=dev).view(len(queries), 5, -1)   # (nq, 5, dim)

preds = []
for s in range(0, len(queries), 256):
    sl = slice(s, s + 256)
    Eb = E[sl]                                     # (c, 5, dim)
    c = Eb.size(0)
    S = torch.einsum("crd,nd->crn", Eb, D)          # (c, 5, n_docs) cosine per review
    if args.method == "maxpool":
        combined = S.max(dim=1).values              # (c, n_docs)
    else:  # rrf
        K = min(args.topk, n_docs)
        combined = torch.zeros(c, n_docs, device=dev)
        for k in range(5):
            vals, idx = S[:, k, :].topk(K, dim=1)
            ranks = torch.arange(1, K + 1, device=dev).float().expand(c, K)
            combined.scatter_add_(1, idx, 1.0 / (args.rrf_k + ranks))
    top = combined.topk(10, dim=1).indices.cpu().numpy()
    preds += [[ids[j] for j in row] for row in top]

if args.mode == "val":
    golds = [q["item_id"] for q in queries]
    r = recall_at_k(preds, golds)
    print(f"late-fusion ({args.method}) {tag} val Recall@10: {r:.4f}")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"latefusion_{args.method},{tag},val,{r:.4f}\n")
else:
    out = {q["query_id"]: pr for q, pr in zip(queries, preds)}
    path = f"outputs/latefusion_{args.method}_{tag}_submission.csv"
    write_submission(out, queries, path)
    print("wrote", path)
