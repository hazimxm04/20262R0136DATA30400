"""BM25 baseline: query = 5 reviews concatenated, doc = catalog metadata.
Usage: python src/02_bm25.py --mode val            (local Recall@10 on held-out train)
       python src/02_bm25.py --mode test           (writes outputs/bm25_test_top10.json)
"""
import argparse, json, os
import bm25s, Stemmer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--fields", default="title,store,features,description")
p.add_argument("--k1", type=float, default=3.0)
p.add_argument("--b", type=float, default=1.0)
args = p.parse_args()
set_seed()

cat = load_catalog()
ids = list(cat.keys())
fields = args.fields.split(",")
docs = [" ".join(str(cat[i][f]) for f in fields) for i in ids]

stemmer = Stemmer.Stemmer("english")
retriever = bm25s.BM25(k1=args.k1, b=args.b)
retriever.index(bm25s.tokenize(docs, stopwords="en", stemmer=stemmer))

if args.mode == "val":
    train = load_instances("train_gold.json")
    _, queries = split_train_val(train)
else:
    queries = load_instances("test_queries.json")

q_text = [" ".join(q["reviews"]) for q in queries]
q_tok = bm25s.tokenize(q_text, stopwords="en", stemmer=stemmer)
res, _ = retriever.retrieve(q_tok, k=10)
preds = [[ids[j] for j in row] for row in res]

os.makedirs("outputs", exist_ok=True)
if args.mode == "val":
    r = recall_at_k(preds, [q["item_id"] for q in queries])
    print(f"BM25 val Recall@10 (fields={fields}, k1={args.k1}, b={args.b}): {r:.4f}")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"bm25,{args.fields},{args.k1},{args.b},val,{r:.4f}\n")
else:
    out = {q["query_id"]: p for q, p in zip(queries, preds)}
    with open("outputs/bm25_test_top10.json", "w") as f:
        json.dump(out, f)
    os.makedirs("outputs", exist_ok=True)
    write_submission(out, queries, "outputs/bm25_submission.csv")
    print("wrote outputs/bm25_submission.csv (rename to studentID_final.csv for Kaggle)")
