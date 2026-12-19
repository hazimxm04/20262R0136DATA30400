"""16_ltr_lexical_v2.py, narrowed to the signal that actually worked: IDF-weighted overlap.

Trajectory so far (mpnet, alpha=0.8, ncand=200, leaves=7, trees=100):
  06_ltr.py              val CV 0.6970   Kaggle 0.72162
  15_ltr_lexical.py      val CV 0.7110   Kaggle 0.74368   (+title_cov, +store_hit)
  16_ltr_lexical_v2.py   val CV 0.7150                    (+title_cov_idf, +store_tok)

16's importance list was the informative part: title_cov_idf scored 4410 against plain
title_cov's 330, and store_tok 4132 against store_hit's 884 -- the IDF/token-fraction versions
did not ADD to the crude ones, they REPLACED them (total lexical importance barely moved). So
more coverage variants are not the lever; sharper IDF weighting is. title_cov_max (124) and
feat_cov (72) were dead weight, and with only 2,000 training queries dead features cost real
capacity, so both are gone here.

Four lexical features, all IDF-shaped:
  title_cov_idf  : IDF-weighted fraction of the candidate title's tokens present in the reviews
                   (carried over unchanged -- the best feature found so far)
  title_top_idf  : of the title's single most distinctive token (highest IDF), did the reviews
                   match it? Scored as max-IDF-among-matched / max-IDF-in-title. Near-duplicate
                   product variants usually differ in exactly one rare token (a model number,
                   a size, a colourway); an averaged coverage score dilutes that token among
                   a dozen generic ones, whereas this feature is about nothing else.
  feat_cov_idf   : the same IDF weighting applied to the `features` field, where model numbers
                   and dimensions live. Plain feat_cov scored 72 (useless), but plain title_cov
                   also collapsed once its IDF version existed -- so the field is worth one
                   more look under the weighting that actually works.
  store_tok      : fraction of the store/brand tokens present (carried over unchanged)

Every feature is computed from catalog text against review text, with no reference to
train_gold membership, so val and test see identical distributions.

No retraining -- reuses the cached doc embeddings.
Beat: val CV 0.7150, Kaggle 0.74368.

  python src/17_ltr_idf.py --mode val  --model outputs/<best_model_dir>
  python src/17_ltr_idf.py --mode test --model outputs/<best_model_dir>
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
store_tok = [toks(cat[i]["store"]) for i in ids]


def build_idf(tok_lists):
    df = Counter()
    for ts in tok_lists:
        df.update(ts)
    return {w: float(np.log(N / (1.0 + c))) for w, c in df.items()}


idf_t = build_idf(title_tok)
idf_f = build_idf(feat_tok)
# precomputed denominators, so the per-pair loop stays cheap
title_idf_sum = [sum(idf_t.get(w, 0.0) for w in ts) for ts in title_tok]
title_idf_max = [max((idf_t.get(w, 0.0) for w in ts), default=0.0) for ts in title_tok]
feat_idf_sum = [sum(idf_f.get(w, 0.0) for w in ts) for ts in feat_tok]
print(f"  idf tables: {len(idf_t)} title tokens, {len(idf_f)} feature tokens", flush=True)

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
         "title_cov_idf", "title_top_idf", "feat_cov_idf", "store_tok"]
KEEP = [i for i, n in enumerate(FEATS) if n not in set(args.drop.split(","))]


def rank(x):
    return (-x).argsort(1).argsort(1).float()


def build(queries):
    nq = len(queries)
    qtext = [" ".join(q["reviews"]) for q in queries]
    qtok_sets = [toks(t) for t in qtext]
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

        tci = np.zeros((c, NC), dtype=np.float32)
        tti = np.zeros((c, NC), dtype=np.float32)
        fci = np.zeros((c, NC), dtype=np.float32)
        stk = np.zeros((c, NC), dtype=np.float32)
        for r in range(c):
            qs = qtok_sets[s + r]
            for j in range(NC):
                k2 = int(cand_np[r, j])
                tt = title_tok[k2]
                if tt:
                    inter = tt & qs
                    if inter:
                        matched = [idf_t.get(w, 0.0) for w in inter]
                        denom = title_idf_sum[k2]
                        if denom > 0:
                            tci[r, j] = sum(matched) / denom
                        mx = title_idf_max[k2]
                        if mx > 0:
                            tti[r, j] = max(matched) / mx
                ft = feat_tok[k2]
                if ft:
                    fi = ft & qs
                    if fi:
                        denom = feat_idf_sum[k2]
                        if denom > 0:
                            fci[r, j] = sum(idf_f.get(w, 0.0) for w in fi) / denom
                st = store_tok[k2]
                if st:
                    stk[r, j] = len(st & qs) / len(st)

        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             S.max(1, keepdim=True).values.expand(c, NC), doclen[cand], tlen[cand],
             torch.tensor(tci, device=dev), torch.tensor(tti, device=dev),
             torch.tensor(fci, device=dev), torch.tensor(stk, device=dev)]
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
    print(f"LTR+idf {args.folds}-fold CV val Recall@10: {r:.4f}   "
          f"(16_lexical_v2 was 0.7150, 15_lexical was 0.7110, plain was 0.6970)")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"ltr_idf,{tag},alpha={args.alpha},ncand={NC},leaves={args.leaves},trees={args.trees},drop={args.drop},val_cv,{r:.4f}\n")
    imp = sorted(zip(ranker().fit(Xv, yv, group=[NC] * nv).feature_importances_.round(0), [FEATS[i] for i in KEEP]), reverse=True)
    print("feature importance:", ", ".join(f"{n}={i}" for i, n in imp))
else:
    m = ranker().fit(Xv, yv, group=[NC] * nv)
    test_q = load_instances("test_queries.json")
    Xt, Ct = build(test_q)
    sc = m.predict(Xt).reshape(len(test_q), NC)
    top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
    path = f"outputs/ltr_idf_{tag}_submission.csv"
    write_submission(out, test_q, path)
    print("wrote", path)
