"""BM25 + dense score fusion (no extra training).
For each query, both score lists are min-max normalised over their top-K candidates
(anything outside the top-K gets 0), then fused = alpha*dense + (1-alpha)*bm25.
  python src/05_fusion.py --mode val  --model outputs/<best_model_dir>     # sweeps alpha, prints Recall@10
  python src/05_fusion.py --mode test --model outputs/<best_model_dir> --alpha 0.7   # writes the submission
"""
import argparse, os
import numpy as np, torch, bm25s, Stemmer
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", required=True)
p.add_argument("--alphas", default="0.5,0.6,0.7,0.8,0.9,1.0")
p.add_argument("--alpha", type=float, default=None, help="required for --mode test")
p.add_argument("--topk", type=int, default=200)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--k1", type=float, default=3.0)
p.add_argument("--b", type=float, default=1.0)
args = p.parse_args()
if args.mode == "test" and args.alpha is None:
    raise SystemExit("--mode test needs --alpha (pick the best one from the val sweep)")
set_seed()
os.makedirs("outputs", exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

cat = load_catalog()
ids = list(cat.keys())
n_docs = len(ids)
if args.mode == "val":
    _, queries = split_train_val(load_instances("train_gold.json"))
else:
    queries = load_instances("test_queries.json")

# ---- BM25 top-K (same setup as 02_bm25.py) ----
fields = ("title", "store", "features", "description")
bm_docs = [" ".join(str(cat[i][f]) for f in fields) for i in ids]
stemmer = Stemmer.Stemmer("english")
bm = bm25s.BM25(k1=args.k1, b=args.b)
bm.index(bm25s.tokenize(bm_docs, stopwords="en", stemmer=stemmer))
K = min(args.topk, n_docs)
q_tok = bm25s.tokenize([" ".join(q["reviews"]) for q in queries], stopwords="en", stemmer=stemmer)
bm_idx, bm_sc = bm.retrieve(q_tok, k=K)
bm_idx = torch.tensor(np.asarray(bm_idx), dtype=torch.long, device=dev)
bm_sc = torch.tensor(np.asarray(bm_sc), dtype=torch.float32, device=dev)
lo, hi = bm_sc[:, -1:], bm_sc[:, :1]
bm_n = (bm_sc - lo) / (hi - lo + 1e-6)          # in [0,1] over the BM25 top-K

# ---- dense query/doc embeddings (doc cache shared with 03_dense.py naming) ----
model = SentenceTransformer(args.model, device=dev)
model.max_seq_length = args.max_len
tag = args.model.rstrip("/").split("/")[-1]
doc_path = f"outputs/docs_{tag}_{args.max_len}.npy"
if os.path.exists(doc_path):
    D = np.load(doc_path)
else:
    dtexts = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
    D = model.encode(dtexts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D.astype(np.float16))
D = torch.tensor(D, dtype=torch.float32, device=dev)
texts = [r for q in queries for r in q["reviews"]]
E = model.encode(texts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
E = E.reshape(len(queries), 5, -1).mean(axis=1)
E = E / np.linalg.norm(E, axis=1, keepdims=True)
Q = torch.tensor(E, dtype=torch.float32, device=dev)

alphas = [args.alpha] if args.mode == "test" else [float(a) for a in args.alphas.split(",")]
preds = {a: [] for a in alphas}
for s in range(0, len(Q), 512):
    S = Q[s:s + 512] @ D.T                                   # cosine scores, (chunk, n_docs)
    v = S.topk(K, dim=1).values
    d_n = ((S - v[:, -1:]) / (v[:, :1] - v[:, -1:] + 1e-6)).clamp(min=0)   # [0,1] over dense top-K
    rows = torch.arange(S.size(0), device=dev).unsqueeze(1)
    b_add = torch.zeros_like(S)
    b_add[rows, bm_idx[s:s + 512]] = bm_n[s:s + 512]
    for a in alphas:
        top = (a * d_n + (1 - a) * b_add).topk(10, dim=1).indices.cpu().numpy()
        preds[a] += [[ids[j] for j in row] for row in top]

if args.mode == "val":
    golds = [q["item_id"] for q in queries]
    best = (-1, None)
    for a in alphas:
        r = recall_at_k(preds[a], golds)
        print(f"alpha={a:.2f} (dense weight)  val Recall@10: {r:.4f}")
        with open("outputs/results_log.csv", "a") as f:
            f.write(f"fusion,{tag},alpha={a},val,{r:.4f}\n")
        best = max(best, (r, a))
    print(f"best alpha={best[1]} -> {best[0]:.4f}   (alpha=1.0 is dense only)")
else:
    out = {q["query_id"]: pr for q, pr in zip(queries, preds[args.alpha])}
    path = f"outputs/fusion_{tag}_a{args.alpha}_submission.csv"
    write_submission(out, queries, path)
    print("wrote", path)
