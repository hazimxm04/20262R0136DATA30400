"""Zero-shot dense retrieval. Each review is embedded separately, the 5 vectors
are averaged into one query vector, and products are ranked by cosine similarity.
Run on the GPU notebook:
  python src/03_dense.py --mode val      # local Recall@10 on the held-out split
  python src/03_dense.py --mode test     # writes outputs/dense_<model>_submission.csv
Use --model to change the encoder (check its model card for Amazon training data first).
"""
import argparse, os
import numpy as np, torch
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--query_prefix", default="")   # e.g. "query: " for e5 models
p.add_argument("--doc_prefix", default="")     # e.g. "passage: " for e5 models
args = p.parse_args()
set_seed()
os.makedirs("outputs", exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

cat = load_catalog()
ids = list(cat.keys())
docs = [args.doc_prefix + ". ".join(str(cat[i][f]) for f in ("title", "store", "features", "description")
                                    if str(cat[i][f]).strip()) for i in ids]

model = SentenceTransformer(args.model, device=dev)
model.max_seq_length = args.max_len
if dev == "cuda":
    model.half()
tag = args.model.split("/")[-1]

doc_path = f"outputs/docs_{tag}_{args.max_len}.npy"
if os.path.exists(doc_path):
    D = np.load(doc_path)
else:
    D = model.encode(docs, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D.astype(np.float16))
D = torch.tensor(D, dtype=torch.float16 if dev == "cuda" else torch.float32, device=dev)

if args.mode == "val":
    _, queries = split_train_val(load_instances("train_gold.json"))
else:
    queries = load_instances("test_queries.json")

texts = [args.query_prefix + r for q in queries for r in q["reviews"]]
E = model.encode(texts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
E = E.reshape(len(queries), 5, -1).mean(axis=1)
E = E / np.linalg.norm(E, axis=1, keepdims=True)
Q = torch.tensor(E, dtype=D.dtype, device=dev)

preds = []
for s in range(0, len(Q), 1024):
    top = (Q[s:s + 1024] @ D.T).topk(10, dim=1).indices.cpu().numpy()
    preds += [[ids[j] for j in row] for row in top]

if args.mode == "val":
    r = recall_at_k(preds, [q["item_id"] for q in queries])
    print(f"Dense {tag} val Recall@10: {r:.4f}")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"dense,{tag},max_len={args.max_len},val,{r:.4f}\n")
else:
    out = {q["query_id"]: pr for q, pr in zip(queries, preds)}
    write_submission(out, queries, f"outputs/dense_{tag}_submission.csv")
    print(f"wrote outputs/dense_{tag}_submission.csv")
