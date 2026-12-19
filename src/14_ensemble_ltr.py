"""06_ltr.py, but adds a second encoder's scores as extra features (model diversity ensemble).

Candidates are generated from --model (the primary, strongest encoder -- mpnet). --model2 (e.g.
your fine-tuned MiniLM) only SCORES those same candidates and contributes a few extra features:
cos2 (mean-query cosine under model2), cos2_gap (how far behind model2's own best candidate this
one is), dense_rank2 (this candidate's rank under model2's own full-catalog ranking). LightGBM
decides how much to trust the second opinion -- same safe "soft feature" pattern as everything
else that worked tonight, nothing hard-coded.

  python src/14_ensemble_ltr.py --mode val  --model outputs/<mpnet_best> --model2 outputs/<minilm_best>
  python src/14_ensemble_ltr.py --mode test --model outputs/<mpnet_best> --model2 outputs/<minilm_best>
"""
import argparse, os
import numpy as np, torch, bm25s, Stemmer, lightgbm as lgb
from sentence_transformers import SentenceTransformer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["val", "test"], default="val")
p.add_argument("--model", required=True, help="primary encoder (used for candidate generation)")
p.add_argument("--model2", required=True, help="secondary encoder (adds extra scoring features only)")
p.add_argument("--alpha", type=float, default=0.8)
p.add_argument("--ncand", type=int, default=200)
p.add_argument("--topk", type=int, default=300)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--trees", type=int, default=100)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--leaves", type=int, default=7)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--min_child", type=int, default=50)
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


def load_doc_cache(model, tag):
    doc_path = f"outputs/docs_{tag}_{args.max_len}.npy"
    if os.path.exists(doc_path):
        return np.load(doc_path).astype(np.float32)
    dt = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
    D = model.encode(dt, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D.astype(np.float16))
    return D


model = SentenceTransformer(args.model, device=dev); model.max_seq_length = args.max_len
tag = args.model.rstrip("/").split("/")[-1]
D = torch.tensor(load_doc_cache(model, tag), dtype=torch.float32, device=dev)

model2 = SentenceTransformer(args.model2, device=dev); model2.max_seq_length = args.max_len
tag2 = args.model2.rstrip("/").split("/")[-1]
D2 = torch.tensor(load_doc_cache(model2, tag2), dtype=torch.float32, device=dev)

doclen = torch.tensor([np.log1p(len(str(cat[i]["description"])) + len(str(cat[i]["features"]))) for i in ids],
                      dtype=torch.float32, device=dev)
tlen = torch.tensor([np.log1p(len(str(cat[i]["title"]))) for i in ids], dtype=torch.float32, device=dev)

FEATS = ["cos", "cos_mean_rev", "cos_min_rev", "cos_max_rev", "cos_std_rev", "cos_gap", "bm25", "bm25_n",
         "bm25_title", "dense_n", "fused", "fused_pos", "bm25_rank", "dense_rank", "q_maxcos", "doclen", "titlelen",
         "cos2", "cos2_gap", "dense_rank2"]
KEEP = [i for i, n in enumerate(FEATS) if n not in set(args.drop.split(","))]


def rank(x):
    return (-x).argsort(1).argsort(1).float()


def build(queries):
    nq = len(queries)
    qtext = [" ".join(q["reviews"]) for q in queries]
    bi, bs = bm_full.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    ti, ts = bm_title.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    review_texts = [r for q in queries for r in q["reviews"]]
    E = model.encode(review_texts, batch_size=args.bs, normalize_embeddings=True,
                     show_progress_bar=True).reshape(nq, 5, -1)
    Em = E.mean(axis=1); Em = Em / np.linalg.norm(Em, axis=1, keepdims=True)
    E = torch.tensor(E, dtype=torch.float32, device=dev); Em = torch.tensor(Em, dtype=torch.float32, device=dev)
    E2 = model2.encode(review_texts, batch_size=args.bs, normalize_embeddings=True,
                       show_progress_bar=True).reshape(nq, 5, -1).mean(axis=1)
    Em2 = torch.tensor(E2 / np.linalg.norm(E2, axis=1, keepdims=True), dtype=torch.float32, device=dev)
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
        S2 = Em2[sl] @ D2.T
        cos2 = g(S2)
        rank2 = rank(S2).gather(1, cand)
        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             S.max(1, keepdim=True).values.expand(c, NC), doclen[cand], tlen[cand],
             cos2, cos2 - cos2.max(1, keepdim=True).values, rank2]
        X.append(torch.stack(f, dim=2).reshape(c * NC, -1).cpu().numpy()); C.append(cand.cpu().numpy())
    return np.concatenate(X)[:, KEEP], np.concatenate(C)


def ranker():
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.trees, learning_rate=args.lr,
                          num_leaves=args.leaves, min_child_samples=args.min_child, importance_type="gain", subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, deterministic=True, force_row_wise=True,
                          verbose=-1)


_, val_q = split_train_val(load_instances("train_gold.json"))
Xv, Cv = build(val_q)
gold = np.array([id2idx[q["item_id"]] for q in val_q])
yv = (Cv == gold[:, None]).astype(int).reshape(-1)
nv = len(val_q)
print(f"candidate recall@{NC}: {(Cv == gold[:, None]).any(1).mean():.4f}   fusion top-10 baseline: "
      f"{(Cv[:, :10] == gold[:, None]).any(1).mean():.4f}")

if args.mode == "val":
    perm = np.random.RandomState(42).permutation(nv)
    hit = np.zeros(nv, dtype=bool)
    for k in range(args.folds):
        te = perm[k::args.folds]; tr = np.setdiff1d(perm, te)
        rows = lambda qs: (qs[:, None] * NC + np.arange(NC)).reshape(-1)
        m = ranker().fit(Xv[rows(tr)], yv[rows(tr)], group=[NC] * len(tr))
        sc = m.predict(Xv[rows(te)]).reshape(len(te), NC)
        top = np.take_along_axis(Cv[te], np.argsort(-sc, axis=1)[:, :10], axis=1)
        hit[te] = (top == gold[te][:, None]).any(1)
    r = hit.mean()
    print(f"ensemble LTR {args.folds}-fold CV val Recall@10: {r:.4f}")
    imp = sorted(zip(ranker().fit(Xv, yv, group=[NC] * nv).feature_importances_.round(0), [FEATS[i] for i in KEEP]), reverse=True)
    print("feature importance:", ", ".join(f"{n}={i}" for i, n in imp))
else:
    m = ranker().fit(Xv, yv, group=[NC] * nv)
    test_q = load_instances("test_queries.json")
    Xt, Ct = build(test_q)
    sc = m.predict(Xt).reshape(len(test_q), NC)
    top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
    path = f"outputs/ensemble_{tag}_{tag2}_submission.csv"
    write_submission(out, test_q, path)
    print("wrote", path)
