"""Pick case-study examples from the LTR cross-validation run (needs outputs/ltr_cv_val.npz from `06_ltr.py --mode val`).
Prints successes, near-misses (true product ranked 11-100 by the fused score) and retrieval misses (not in the top 100).
Run locally; do NOT paste review text anywhere outside your machine (assignment privacy rule).
  python src/07_cases.py --n 3 > outputs/cases.txt
"""
import argparse
import numpy as np
from common import *

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=3)
p.add_argument("--chars", type=int, default=250)
args = p.parse_args()
set_seed()

z = np.load("outputs/ltr_cv_val.npz")
top, cand, gold = z["top"], z["cand"], z["gold"]
cat = load_catalog(); ids = list(cat.keys())
_, val_q = split_train_val(load_instances("train_gold.json"))
rng = np.random.RandomState(42)


def show(i, label):
    q = val_q[i]
    pos = np.where(cand[i] == gold[i])[0]
    print(f"\n=== {label} | val query {i} | true product {ids[gold[i]]} | "
          f"fused rank {pos[0] + 1 if len(pos) else '>100'} | final top-10 rank "
          f"{(list(top[i]).index(gold[i]) + 1) if gold[i] in top[i] else 'not in top 10'}")
    for r in q["reviews"]:
        print("  review:", r[:args.chars])
    g = cat[ids[gold[i]]]
    print(f"  TRUE   : {g['title'][:120]} | {g['store']}")
    for j in top[i][:3]:
        print(f"  pred   : {cat[ids[j]]['title'][:120]} | {cat[ids[j]]['store']}")


hit1 = np.array([gold[i] == top[i][0] for i in range(len(gold))])
in_top10 = np.array([gold[i] in top[i] for i in range(len(gold))])
in_cand = (cand == gold[:, None]).any(1)
print(f"top-1 correct: {hit1.mean():.4f}   in top-10: {in_top10.mean():.4f}   in top-100 candidates: {in_cand.mean():.4f}")
for name, mask in [("SUCCESS (rank 1)", hit1), ("NEAR MISS (in candidates, not top 10)", in_cand & ~in_top10),
                   ("RETRIEVAL MISS (not in top 100)", ~in_cand)]:
    idx = np.where(mask)[0]
    print(f"\n##### {name}: {len(idx)} queries")
    for i in rng.choice(idx, size=min(args.n, len(idx)), replace=False):
        show(int(i), name)
