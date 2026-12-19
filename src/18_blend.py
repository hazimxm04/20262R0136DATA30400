"""Reciprocal-rank fusion of two or more finished submission CSVs. No GPU, no training.

Why this is worth a submission even though the pipeline has plateaued: the 256-token and
384-token systems score almost identically (0.74529 and 0.74468) but are built on DIFFERENT
document encodings, so the products they rank 11th instead of 10th are not the same products.
Blending two systems of equal strength and partly independent errors is the one remaining move
that does not depend on a validation decision -- and validation has already failed twice to
predict leaderboard direction, which is exactly why a non-validation-guided move is attractive
here.

RRF scores each candidate by sum over input lists of 1 / (k + rank), rank starting at 1.
It is rank-based, so it needs no score calibration between the systems, and k damps the
influence of any single list's top slot (k=60 is the standard choice from the TREC literature).

  python src/18_blend.py --out outputs/blend_submission.csv \
      outputs/ltr_lexical_v2_<tag>_submission.csv \
      outputs/<the 384 submission>.csv

Pass --weights to favour the stronger system, e.g. --weights 1.0,0.8 (default: equal).
Prints how much the blend disagrees with its first input, which is the useful diagnostic: near
0% means the blend is the first system and submitting it is pointless; a very high number means
the inputs disagree so much that one of them is probably much weaker.
"""
import argparse, csv, os
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("subs", nargs="+", help="two or more submission CSVs, strongest first")
p.add_argument("--out", default="outputs/blend_submission.csv")
p.add_argument("--k", type=float, default=60.0, help="RRF damping constant")
p.add_argument("--weights", default="", help="comma-separated, one per input; default equal")
args = p.parse_args()

if len(args.subs) < 2:
    raise SystemExit("need at least two submission CSVs to blend")

if args.weights:
    weights = [float(w) for w in args.weights.split(",")]
    if len(weights) != len(args.subs):
        raise SystemExit(f"--weights has {len(weights)} values but {len(args.subs)} files were given")
else:
    weights = [1.0] * len(args.subs)


def load(path):
    """-> (ordered list of query_ids, dict query_id -> list of 10 item_ids)"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    if header[0] != "query_id":
        raise SystemExit(f"{path}: first column is {header[0]!r}, expected 'query_id'")
    order = [r[0] for r in body]
    return order, {r[0]: r[1:11] for r in body}


order, first = load(args.subs[0])
tables = [first]
for path in args.subs[1:]:
    o, t = load(path)
    if set(o) != set(order):
        raise SystemExit(f"{path}: query_id set differs from {args.subs[0]}")
    tables.append(t)
print(f"loaded {len(tables)} submissions, {len(order)} queries each")

out = {}
changed_top1 = 0
changed_slots = 0
for qid in order:
    score = defaultdict(float)
    for t, w in zip(tables, weights):
        for rank, item in enumerate(t[qid], start=1):
            score[item] += w / (args.k + rank)
    # ties broken by the strongest system's own order, then by id for determinism
    base = {item: i for i, item in enumerate(first[qid])}
    ranked = sorted(score, key=lambda it: (-score[it], base.get(it, 99), it))[:10]
    if len(ranked) < 10:                      # only possible if an input had duplicates
        for item in first[qid]:
            if item not in ranked:
                ranked.append(item)
            if len(ranked) == 10:
                break
    assert len(ranked) == 10 and len(set(ranked)) == 10, qid
    out[qid] = ranked
    if ranked[0] != first[qid][0]:
        changed_top1 += 1
    changed_slots += sum(a != b for a, b in zip(ranked, first[qid]))

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
    for qid in order:
        w.writerow([qid] + out[qid])

n = len(order)
print(f"wrote {args.out}")
print(f"disagreement with {os.path.basename(args.subs[0])}: "
      f"top-1 changed on {changed_top1}/{n} queries ({changed_top1 / n:.1%}), "
      f"{changed_slots / (10 * n):.1%} of all top-10 slots")
print("-> near 0%: the blend is essentially the first system, do not bother submitting")
print("-> 5-25%: the systems differ usefully, worth one submission")
print("-> above ~50%: the inputs disagree a lot; check they are both genuinely strong")
