"""15_ltr_lexical.py, extended. Six lexical-overlap features instead of two.

15_ltr_lexical.py added title_cov + store_hit and moved val CV 0.6970 -> 0.7110 and Kaggle
0.72162 -> 0.74368. This script pushes the same idea further along four axes:

  title_cov      : fraction of the candidate TITLE's content tokens present in the 5 reviews
                   (unchanged from 15_ltr_lexical.py, kept as the reference feature)
  title_cov_idf  : the same coverage, but IDF-weighted over catalog titles -- matching a rare
                   brand or model token counts far more than matching "stainless" or "black".
                   Plain coverage treats every title word as equally informative, which is
                   almost certainly throwing away the most discriminative part of the signal.
  title_cov_max  : max over the 5 reviews INDIVIDUALLY of per-review title coverage. Pooled
                   coverage over all 5 concatenated reviews washes out the case where one
                   review names the product precisely and the other four are vague.
  feat_cov       : coverage of the candidate's `features` field, which carries model numbers,
                   sizes and materials that titles often omit.
  store_hit      : 1 if the store/brand string appears verbatim in the reviews (from 15).
  store_tok      : fraction of the store's tokens present -- a softer version of store_hit,
                   which is brittle for multi-word brands ("Hamilton Beach" etc).

Like 15_ltr_lexical.py, every feature is computed from catalog text against review text, with
no reference to train_gold membership, so val and test see identical feature distributions.
(This is the property cat_known in 12_ltr_category.py did NOT have, which is why its +0.083
val gain was an artefact.)

No retraining -- reuses the cached doc embeddings.
Baselines to beat: val CV 0.7110, Kaggle 0.74368.

  python src/16_ltr_lexical_v2.py --mode val  --model outputs/<best_model_dir>
  python src/16_ltr_lexical_v2.py --mode test --model outputs/<best_model_dir>

Ablate any feature with --drop, e.g. --drop doclen,titlelen,title_cov_max
"""
import argparse, os, re
from collections import Counter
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

# ---------------- lexical side tables (CPU, built once) ----------------
_W = re.compile(r"[a-z0-9]+")
_STOP = set("the a an and or of for with to in on at by from is are this that it its as be".split())


def toks(t):
    return {w for w in _W.findall(str(t).lower()) if w not in _STOP and len(w) > 1}


print("building lexical tables...", flush=True)
title_tok = [toks(cat[i]["title"]) for i in ids]
feat_tok = [toks(cat[i]["features"]) for i in ids]
store_low = [str(cat[i]["store"]).lower().strip() for i in ids]
store_tok = [toks(cat[i]["store"]) for i in ids]

# IDF over catalog titles: rare tokens (brands, model numbers) weigh more than generic ones.
_df = Counter()
for tt in title_tok:
    _df.update(tt)
_idf = {w: float(np.log(N / (1.0 + c))) for w, c in _df.items()}
title_idf_sum = [sum(_idf.get(w, 0.0) for w in tt) for tt in title_tok]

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
         "title_cov", "title_cov_idf", "title_cov_max", "feat_cov", "store_hit", "store_tok"]
KEEP = [i for i, n in enumerate(FEATS) if n not in set(args.drop.split(","))]


def rank(x):
    return (-x).argsort(1).argsort(1).float()


def build(queries):
    nq = len(queries)
    qtext = [" ".join(q["reviews"]) for q in queries]
    qtok_sets = [toks(t) for t in qtext]
    qtok_rev = [[toks(r) for r in q["reviews"]] for q in queries]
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
        covi = np.zeros((c, NC), dtype=np.float32)
        covm = np.zeros((c, NC), dtype=np.float32)
        fcov = np.zeros((c, NC), dtype=np.float32)
        shit = np.zeros((c, NC), dtype=np.float32)
        stok = np.zeros((c, NC), dtype=np.float32)
        for r in range(c):
            qi = s + r
            qs, ql, qrevs = qtok_sets[qi], qlow[qi], qtok_rev[qi]
            for j in range(NC):
                k2 = int(cand_np[r, j])
                tt = title_tok[k2]
                if tt:
                    inter = tt & qs
                    cov[r, j] = len(inter) / len(tt)
                    denom = title_idf_sum[k2]
                    if denom > 0:
                        covi[r, j] = sum(_idf.get(w, 0.0) for w in inter) / denom
                    best = 0.0
                    for qr in qrevs:
                        h = len(tt & qr) / len(tt)
                        if h > best:
                            best = h
                    covm[r, j] = best
                ft = feat_tok[k2]
                if ft:
                    fcov[r, j] = len(ft & qs) / len(ft)
                st = store_low[k2]
                if st and st in ql:
                    shit[r, j] = 1.0
                stt = store_tok[k2]
                if stt:
                    stok[r, j] = len(stt & qs) / len(stt)

        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             S.max(1, keepdim=True).values.expand(c, NC), doclen[cand], tlen[cand],
             torch.tensor(cov, device=dev), torch.tensor(covi, device=dev),
             torch.tensor(covm, device=dev), torch.tensor(fcov, device=dev),
             torch.tensor(shit, device=dev), torch.tensor(stok, device=dev)]
        X.append(torch.stack(f, dim=2).reshape(c * NC, -1).cpu().numpy()); C.append(cand_np)
        print(f"  features {min(s + 256, nq)}/{nq}", flush=True)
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
    print(f"LTR+lexical-v2 {args.folds}-fold CV val Recall@10: {r:.4f}   "
          f"(15_ltr_lexical.py was 0.7110, plain 06_ltr.py was 0.6970)")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"ltr_lexical_v2,{tag},alpha={args.alpha},ncand={NC},leaves={args.leaves},trees={args.trees},drop={args.drop},val_cv,{r:.4f}\n")
    imp = sorted(zip(ranker().fit(Xv, yv, group=[NC] * nv).feature_importances_.round(0), [FEATS[i] for i in KEEP]), reverse=True)
    print("feature importance:", ", ".join(f"{n}={i}" for i, n in imp))
else:
    m = ranker().fit(Xv, yv, group=[NC] * nv)
    test_q = load_instances("test_queries.json")
    Xt, Ct = build(test_q)
    sc = m.predict(Xt).reshape(len(test_q), NC)
    top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
    path = f"outputs/ltr_lexical_v2_{tag}_submission.csv"
    write_submission(out, test_q, path)
    print("wrote", path)
