"""Zero-cost oracle check: is category_path worth pursuing at all?

category_path is attached to all 20,000 train_gold instances (so we know the TRUE category
for 20,000 of the 50,000 catalog products, just by reading item_id -> category_path off
train_gold -- no model needed). It is NOT in catalog.json and NOT on test queries.

This script re-ranks the already-computed fused top-100 candidates (outputs/ltr_cv_val.npz,
written by 06_ltr.py --mode val) by: does this candidate's catalog item_id have a KNOWN
category (from the 20,000-item map) that matches the val query's TRUE category_path? Known
matches are promoted to the front (ties broken by original fused rank), everything else keeps
its original order. This is an UPPER-BOUND estimate (it uses the ground-truth category "for
free," which you won't have on real test queries -- you'd need to train a classifier to
predict it there), and only covers the 40% of the catalog whose category we actually know, so
if anything it UNDER-states the ceiling of an approach that also predicts categories for the
other 60%. If this oracle doesn't move val Recall@10 much, don't bother building classifiers.

Needs outputs/ltr_cv_val.npz to already exist (from a prior `python src/06_ltr.py --mode val` run).
  python src/10_category_oracle.py
"""
import numpy as np
from common import *

cat = load_catalog()
ids = list(cat.keys())
id2idx = {i: n for n, i in enumerate(ids)}

train_all = load_instances("train_gold.json")
known_cat = {}                                   # catalog-index -> category_path, for the 20,000 known
for t in train_all:
    known_cat[id2idx[t["item_id"]]] = t["category_path"]
print(f"known category for {len(known_cat)}/{len(ids)} catalog products "
      f"({len(known_cat) / len(ids):.1%})")

_, val_q = split_train_val(train_all)
query_true_cat = [q["category_path"] for q in val_q]

d = np.load("outputs/ltr_cv_val.npz")
Cv, gold = d["cand"], d["gold"]
check_gold = np.array([id2idx[q["item_id"]] for q in val_q])
assert (gold == check_gold).all(), "val split / npz mismatch -- rerun 06_ltr.py --mode val first"

nv, NC = Cv.shape
base_top10 = (Cv[:, :10] == gold[:, None]).any(1).mean()
cur_ltr = (d["top"] == gold[:, None]).any(1).mean() if "top" in d else None

boosted_hit = np.zeros(nv, dtype=bool)
n_boostable = 0   # queries where >=1 candidate actually has a known matching category
for i in range(nv):
    cand = Cv[i]
    match = np.array([known_cat.get(c) == query_true_cat[i] for c in cand])
    if match.any():
        n_boostable += 1
    order = np.argsort(-match.astype(int), kind="stable")   # stable: ties keep original fused order
    top10 = cand[order][:10]
    boosted_hit[i] = gold[i] in top10

r = boosted_hit.mean()
print(f"\nfused top-10 baseline (no category): {base_top10:.4f}")
if cur_ltr is not None:
    print(f"current LTR reranker Recall@10:       {cur_ltr:.4f}")
print(f"oracle category-boost Recall@10:      {r:.4f}   "
      f"({n_boostable}/{nv} queries had >=1 known-category candidate in their top {NC})")
print(f"\n--> upper bound on gain from category info (40% catalog coverage, ground-truth labels): "
      f"{r - (cur_ltr if cur_ltr is not None else base_top10):+.4f}")
