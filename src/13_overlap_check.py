"""Do test answers overlap with train_gold answers? (needed before excluding train golds)

We can't see test answers, but we can see how often a submission's predictions land on a
train_gold product. On VAL the tr-split golds are provably wrong answers (all 20,000 gold ids are
unique), so that rate is the 'no overlap' reference. If test answers were ALSO disjoint from
train golds, the test rate should look similar (a bit higher: 40% vs 36% of the catalog is flagged).
If test answers overlapped with train golds, the test top-1 rate would be clearly HIGHER.
  python src/13_overlap_check.py --sub outputs/<a submission csv>   (use the 0.65646 LTR file)
"""
import argparse, csv
import numpy as np
from common import *

p = argparse.ArgumentParser()
p.add_argument("--sub", required=True)
args = p.parse_args()

cat = load_catalog(); ids = list(cat.keys()); id2idx = {i: n for n, i in enumerate(ids)}
train_all = load_instances("train_gold.json")
tr_part, val_q = split_train_val(train_all)
tr_set = {t["item_id"] for t in tr_part}; all_set = {t["item_id"] for t in train_all}

d = np.load("outputs/ltr_cv_val.npz")
top = d["top"]                                   # val out-of-fold LTR top-10 (catalog idx)
tr_idx = np.array([id2idx[i] for i in tr_set])
v1 = np.isin(top[:, 0], tr_idx).mean(); v10 = np.isin(top, tr_idx).mean()
print(f"VAL (answers known to be NOT in the tr golds): top-1 in tr golds {v1:.3f} | top-10 slots in tr golds {v10:.3f}")

rows = list(csv.reader(open(args.sub)))[1:]
t1 = np.mean([r[1] in all_set for r in rows]); t10 = np.mean([x in all_set for r in rows for x in r[1:11]])
print(f"TEST ({args.sub}): top-1 in train golds {t1:.3f} | top-10 slots in train golds {t10:.3f}")
print("catalog share flagged: val 0.360, test 0.400")
print("-> test top-1 rate about val's (x1.1) = answers look disjoint from train golds (exclusion is safe).")
print("-> test top-1 rate clearly higher = test answers overlap train golds (do NOT exclude).")

# honest exclusion check on the fused order for val
cand, gold = d["cand"], d["gold"]
hit = np.array([gold[i] in cand[i][~np.isin(cand[i], tr_idx)][:10] for i in range(len(cand))]).mean()
print(f"\nfused top-10 on val, excluding tr golds: {hit:.4f}   (no exclusion: {(cand[:, :10] == gold[:, None]).any(1).mean():.4f})")
