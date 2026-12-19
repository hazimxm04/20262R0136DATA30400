"""06_ltr.py + two lexical-overlap features. No retraining -- reuses cached embeddings.

The existing 17 features are all score-shaped (cosines, BM25 values, ranks). None of them
measures direct lexical coverage between the reviews and the candidate's own title/brand.
BM25 over the concatenated doc is dominated by long description fields, so a short precise
title contributes little. These two features isolate that signal:
  title_cov : fraction of the candidate TITLE's content tokens that appear in the 5 reviews
  store_hit : 1 if the candidate's store/brand string appears in the reviews

Both target near-duplicate product variants, which is where the current pipeline loses.
Neither feature references train_gold membership, so val and test see identical feature
distributions (this is what went wrong with cat_known in 12_ltr_category.py).

Baseline to beat: 0.6970 (mpnet, alpha=0.8, ncand=200, leaves=7, trees=100).

  python src/15_ltr_lexical.py --mode val  --model outputs/<best_model_dir>
  python src/15_ltr_lexical.py --mode test --model outputs/<best_model_dir>
"""
import argparse, os, re
import numpy as np, torch, bm25s, Stemmer, lightgbm as lgb
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", required=True)
p.add_argument("--alpha", type=float, default=0.8)
p.add_argument("--ncand", type=int, default=200)
p.add_argument("--topk", type=int, default=300)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--trees", type=int, default=100)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--leaves", type=int, default=7)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--min_child", type=int, default=20)
p.add_argument("--drop", default="doclen,titlelen")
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

# ---- lexical side tables (CPU, built once) ----
_W = re.compile(r"[a-z0-9]+")
_STOP = set("the a an and or of for with to in on at by from is are this that it its as be".split())


def toks(t):
    return {w for w in _W.findall(str(t).lower()) if w not in _STOP and len(w) > 1}


title_tok = [toks(cat[i]["title"]) for i in ids]
store_low = [str(cat[i]["store"]).lower().strip() for i in ids]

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
         "bm25_title", "dense_n", "fused", "fused_pos", "bm25_rank", "dense_rank", "q_maxcos", "doclen", "titlelen",
         "title_cov", "store_hit"]
KEEP = [i for i, n in enumerate(FEATS) if n not in set(args.drop.split(","))]


def rank(x):
    return (-x).argsort(1).argsort(1).float()


def build(queries):
    nq = len(queries)
    qtext = [" ".join(q["reviews"]) for q in queries]
    qtok_sets = [toks(t) for t in qtext]
    qlow = [t.lower() for t in qtext]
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
        cand_np = cand.cpu().numpy()
        cov = np.zeros((c, NC), dtype=np.float32)
        hit = np.zeros((c, NC), dtype=np.float32)
        for r in range(c):
            qs, ql = qtok_sets[s + r], qlow[s + r]
            for j in range(NC):
                k2 = cand_np[r, j]
                tt = title_tok[k2]
                if tt:
                    cov[r, j] = len(tt & qs) / len(tt)
                st = store_low[k2]
                if st and st in ql:
                    hit[r, j] = 1.0
        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             S.max(1, keepdim=True).values.expand(c, NC), doclen[cand], tlen[cand],
             torch.tensor(cov, device=dev), torch.tensor(hit, device=dev)]
        X.append(torch.stack(f, dim=2).reshape(c * NC, -1).cpu().numpy()); C.append(cand_np)
    return np.concatenate(X)[:, KEEP], np.concatenate(C)


def ranker():
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.trees, learning_rate=args.lr,
                          num_leaves=args.leaves, min_child_samples=args.min_child, importance_type="gain",
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                          deterministic=True, force_row_wise=True, verbose=-1)


_, val_q = split_train_val(load_instances("train_gold.json"))
Xv, Cv = build(val_q)
gold = np.array([id2idx[q["item_id"]] for q in val_q])
yv = (Cv == gold[:, None]).astype(int).reshape(-1)
nv = len(val_q)
print(f"candidate recall@{NC}: {(Cv == gold[:, None]).any(1).mean():.4f}   fusion top-10 baseline: "
      f"{(Cv[:, :10] == gold[:, None]).any(1).mean():.4f}")

if args.mode == "val":
    perm = np.random.RandomState(42).permutation(nv)
    hit_ = np.zeros(nv, dtype=bool)
    for k in range(args.folds):
        te = perm[k::args.folds]; tr = np.setdiff1d(perm, te)
        rows = lambda qs: (qs[:, None] * NC + np.arange(NC)).reshape(-1)
        m = ranker().fit(Xv[rows(tr)], yv[rows(tr)], group=[NC] * len(tr))
        sc = m.predict(Xv[rows(te)]).reshape(len(te), NC)
        top = np.take_along_axis(Cv[te], np.argsort(-sc, axis=1)[:, :10], axis=1)
        hit_[te] = (top == gold[te][:, None]).any(1)
    r = hit_.mean()
    print(f"LTR+lexical {args.folds}-fold CV val Recall@10: {r:.4f}   (baseline: 0.6970)")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"ltr_lexical,{tag},alpha={args.alpha},ncand={NC},leaves={args.leaves},trees={args.trees},val_cv,{r:.4f}\n")
    imp = sorted(zip(ranker().fit(Xv, yv, group=[NC] * nv).feature_importances_.round(0), [FEATS[i] for i in KEEP]), reverse=True)
    print("feature importance:", ", ".join(f"{n}={i}" for i, n in imp))
else:
    m = ranker().fit(Xv, yv, group=[NC] * nv)
    test_q = load_instances("test_queries.json")
    Xt, Ct = build(test_q)
    sc = m.predict(Xt).reshape(len(test_q), NC)
    top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
    path = f"outputs/ltr_lexical_{tag}_submission.csv"
    write_submission(out, test_q, path)
    print("wrote", path)
