"""Learning-to-rank reranker (LightGBM LambdaRank) on top of BM25+dense fusion.
1. Candidates: top-NC products by the fused score (alpha=0.8 by default).
2. Features per (query, product): dense cosine (mean query + per-review min/max/mean/std), BM25 scores
   (full text and title only), normalised scores, ranks inside the candidate list, doc length, ...
3. Ranker is trained on the VAL split only: the fine-tuned encoder never saw those queries, so its
   scores there look like they will on test. (Train-split queries would have inflated cosines.)
   --mode val : 5-fold cross-validation on val queries, reports Recall@10 vs the fusion baseline
   --mode test: trains on all val queries, writes outputs/ltr_<tag>_submission.csv
  python src/06_ltr.py --mode val  --model outputs/<best_model_dir>
  python src/06_ltr.py --mode test --model outputs/<best_model_dir>
"""
import argparse, os
import numpy as np, torch, bm25s, Stemmer, lightgbm as lgb
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", required=True)
p.add_argument("--alpha", type=float, default=0.8)
p.add_argument("--ncand", type=int, default=100)
p.add_argument("--topk", type=int, default=300)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--trees", type=int, default=300)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--leaves", type=int, default=31)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--min_child", type=int, default=20)
p.add_argument("--drop", default="", help="comma-separated feature names to leave out, e.g. doclen,titlelen")
p.add_argument("--exclude_known", action="store_true",
               help="push products that are train_gold answers to the bottom of the ranking (assumes test "
                    "answers are disjoint from train answers). Honest val: only the tr-split golds are excluded.")
args = p.parse_args()
set_seed()
os.makedirs("outputs", exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

cat = load_catalog()
ids = list(cat.keys()); id2idx = {i: n for n, i in enumerate(ids)}
N = len(ids); K = min(args.topk, N); NC = min(args.ncand, N)
fields = ("title", "store", "features", "description")
stemmer = Stemmer.Stemmer("english")
bm_full = bm25s.BM25(k1=3.0, b=1.0)
bm_full.index(bm25s.tokenize([" ".join(str(cat[i][f]) for f in fields) for i in ids], stopwords="en", stemmer=stemmer))
bm_title = bm25s.BM25(k1=1.5, b=0.75)
bm_title.index(bm25s.tokenize([str(cat[i]["title"]) for i in ids], stopwords="en", stemmer=stemmer))

model = SentenceTransformer(args.model, device=dev)
model.max_seq_length = args.max_len
tag = args.model.rstrip("/").split("/")[-1]
doc_path = f"outputs/docs_{tag}_{args.max_len}.npy"
if os.path.exists(doc_path):
    D = np.load(doc_path)
else:
    dt = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
    D = model.encode(dt, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D.astype(np.float16))
D = torch.tensor(D, dtype=torch.float32, device=dev)
doclen = torch.tensor([np.log1p(len(str(cat[i]["description"])) + len(str(cat[i]["features"]))) for i in ids],
                      dtype=torch.float32, device=dev)
tlen = torch.tensor([np.log1p(len(str(cat[i]["title"]))) for i in ids], dtype=torch.float32, device=dev)

FEATS = ["cos", "cos_mean_rev", "cos_min_rev", "cos_max_rev", "cos_std_rev", "cos_gap", "bm25", "bm25_n",
         "bm25_title", "dense_n", "fused", "fused_pos", "bm25_rank", "dense_rank", "q_maxcos", "doclen", "titlelen"]


KEEP = [i for i, n in enumerate(FEATS) if n not in set(args.drop.split(","))]


def rank(x):
    return (-x).argsort(1).argsort(1).float()


def build(queries):
    nq = len(queries)
    qtext = [" ".join(q["reviews"]) for q in queries]
    bi, bs = bm_full.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    ti, ts = bm_title.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    E = model.encode([r for q in queries for r in q["reviews"]], batch_size=args.bs,
                     normalize_embeddings=True, show_progress_bar=True).reshape(nq, 5, -1)
    Em = E.mean(axis=1); Em = Em / np.linalg.norm(Em, axis=1, keepdims=True)
    E = torch.tensor(E, dtype=torch.float32, device=dev); Em = torch.tensor(Em, dtype=torch.float32, device=dev)
    bi, ti = [torch.tensor(np.asarray(a), dtype=torch.long, device=dev) for a in (bi, ti)]
    bs, ts = [torch.tensor(np.asarray(a), dtype=torch.float32, device=dev) for a in (bs, ts)]
    X, C = [], []
    for s in range(0, nq, 256):
        sl = slice(s, s + 256)
        S = Em[sl] @ D.T
        c = S.size(0); rows = torch.arange(c, device=dev).unsqueeze(1)
        v = S.topk(K, dim=1).values
        d_n = ((S - v[:, -1:]) / (v[:, :1] - v[:, -1:] + 1e-6)).clamp(min=0)
        b_raw = torch.zeros_like(S); b_raw[rows, bi[sl]] = bs[sl]
        bn = (bs[sl] - bs[sl][:, -1:]) / (bs[sl][:, :1] - bs[sl][:, -1:] + 1e-6)
        b_n = torch.zeros_like(S); b_n[rows, bi[sl]] = bn
        t_raw = torch.zeros_like(S); t_raw[rows, ti[sl]] = ts[sl]
        fused = args.alpha * d_n + (1 - args.alpha) * b_n
        fv, cand = fused.topk(NC, dim=1)
        g = lambda M: M.gather(1, cand)
        cos = g(S)
        rc = torch.einsum("crd,cnd->cnr", E[sl], D[cand])
        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             S.max(1, keepdim=True).values.expand(c, NC), doclen[cand], tlen[cand]]
        X.append(torch.stack(f, dim=2).reshape(c * NC, -1).cpu().numpy()); C.append(cand.cpu().numpy())
    return np.concatenate(X)[:, KEEP], np.concatenate(C)


def ranker():
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.trees, learning_rate=args.lr,
                          num_leaves=args.leaves, min_child_samples=args.min_child, importance_type="gain", subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, deterministic=True, force_row_wise=True,
                          verbose=-1)


train_all = load_instances("train_gold.json")
tr_part, val_q = split_train_val(train_all)
tr_gold = np.array([id2idx[t["item_id"]] for t in tr_part])      # val CV: exclude only these
all_gold = np.array([id2idx[t["item_id"]] for t in train_all])    # test: exclude all 20,000
sfx = "_excl" if args.exclude_known else ""
Xv, Cv = build(val_q)
gold = np.array([id2idx[q["item_id"]] for q in val_q])
yv = (Cv == gold[:, None]).astype(int).reshape(-1)
nv = len(val_q)
print(f"candidate recall@{NC}: {(Cv == gold[:, None]).any(1).mean():.4f}   fusion top-10 baseline: "
      f"{(Cv[:, :10] == gold[:, None]).any(1).mean():.4f}")

if args.mode == "val":
    perm = np.random.RandomState(42).permutation(nv)
    hit = np.zeros(nv, dtype=bool)
    cv_top = np.zeros((nv, 10), dtype=int)
    for k in range(args.folds):
        te = perm[k::args.folds]; tr = np.setdiff1d(perm, te)
        rows = lambda qs: (qs[:, None] * NC + np.arange(NC)).reshape(-1)
        m = ranker().fit(Xv[rows(tr)], yv[rows(tr)], group=[NC] * len(tr))
        sc = m.predict(Xv[rows(te)]).reshape(len(te), NC)
        if args.exclude_known:
            sc = np.where(np.isin(Cv[te], tr_gold), -1e9, sc)
        top = np.take_along_axis(Cv[te], np.argsort(-sc, axis=1)[:, :10], axis=1)
        hit[te] = (top == gold[te][:, None]).any(1)
        cv_top[te] = top
    np.savez(f"outputs/ltr_cv_val{sfx}.npz", top=cv_top, cand=Cv, gold=gold)   # out-of-fold rankings, used by 07_cases.py
    r = hit.mean()
    print(f"LTR {args.folds}-fold CV val Recall@10: {r:.4f}")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"ltr,{tag},alpha={args.alpha},ncand={NC},leaves={args.leaves},trees={args.trees},drop={args.drop},val_cv,{r:.4f}\n")
    imp = sorted(zip(ranker().fit(Xv, yv, group=[NC] * nv).feature_importances_.round(0), [FEATS[i] for i in KEEP]), reverse=True)
    print("feature importance:", ", ".join(f"{n}={i}" for i, n in imp))
else:
    m = ranker().fit(Xv, yv, group=[NC] * nv)
    test_q = load_instances("test_queries.json")
    Xt, Ct = build(test_q)
    sc = m.predict(Xt).reshape(len(test_q), NC)
    if args.exclude_known:
        sc = np.where(np.isin(Ct, all_gold), -1e9, sc)
    top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
    path = f"outputs/ltr_{tag}{sfx}_submission.csv"
    write_submission(out, test_q, path)
    print("wrote", path)
