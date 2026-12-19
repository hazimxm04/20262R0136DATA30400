"""06_ltr.py + two new features from category_path.

category_path is known for free for 40% of the catalog (any product that is a train_gold
gold answer -- a fixed catalog fact, true for train AND test). The other 60%, and every
query, need a classifier. 11_category_classifier.py showed: catalog classifier 77.6% held-out
acc, query classifier 68.9% held-out acc (500 classes) -- decent signal, but HARD boosting by
predicted category actively hurt (0.4785 vs 0.6375 baseline) because a confidently-wrong guess
derails the ranking. This script instead feeds category info to LightGBM as two SOFT features
so it can learn how much to trust them, rather than enforcing a hard rule:
  cat_prob  : P(candidate's category | query reviews), from the query classifier's softmax --
              continuous, graded, doesn't require the top-1 guess to be right.
  cat_known : 1 if the candidate's category is a ground-truth catalog fact (not a classifier
              guess) -- tells the ranker how much to trust cat_prob for this row.

HONEST-VAL FIX (important): known_idx is built from all 20,000 train_gold rows, which INCLUDES
the 2,000 val rows. So on val, every query's gold candidate would get cat_known=1 plus its TRUE
category for free, and the ranker would learn "cat_known=1 and high cat_prob => this is the
answer". At test time the gold is a train_gold item only ~10-15% of the time (measured with
13_overlap_check.py), so that rule misfires and you get a great CV with a broken submission --
the same train/serve mismatch documented for q_head further down. In --mode val we therefore
drop the val golds from the catalog-side "known" set, so val simulates test conditions.

Everything else (BM25, dense fusion, candidate generation, the original 15 features, CV
procedure) is identical to 06_ltr.py; this isolates the one change we're testing.

Defaults below match the configuration that produced the 0.6970 mpnet LTR baseline, so a bare
run is directly comparable. Baseline to beat: 0.6970.

  python src/12_ltr_category.py --mode val  --model outputs/<best_model_dir>
  python src/12_ltr_category.py --mode test --model outputs/<best_model_dir>
"""
import argparse, os
import numpy as np, torch, torch.nn.functional as F, bm25s, Stemmer, lightgbm as lgb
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
p.add_argument("--drop", default="doclen,titlelen", help="comma-separated feature names to leave out")
p.add_argument("--probe_epochs", type=int, default=30)
p.add_argument("--probe_lr", type=float, default=1e-3)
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
    D_np = np.load(doc_path).astype(np.float32)
else:
    dt = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
    D_np = model.encode(dt, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    np.save(doc_path, D_np.astype(np.float16))
D = torch.tensor(D_np, dtype=torch.float32, device=dev)
doclen = torch.tensor([np.log1p(len(str(cat[i]["description"])) + len(str(cat[i]["features"]))) for i in ids],
                      dtype=torch.float32, device=dev)
tlen = torch.tensor([np.log1p(len(str(cat[i]["title"]))) for i in ids], dtype=torch.float32, device=dev)

FEATS = ["cos", "cos_mean_rev", "cos_min_rev", "cos_max_rev", "cos_std_rev", "cos_gap", "bm25", "bm25_n",
         "bm25_title", "dense_n", "fused", "fused_pos", "bm25_rank", "dense_rank", "q_maxcos", "doclen", "titlelen",
         "cat_prob", "cat_known"]
KEEP = [i for i, n in enumerate(FEATS) if n not in set(args.drop.split(","))]


def rank(x):
    return (-x).argsort(1).argsort(1).float()


# ---------------- category classifiers (shared with 11_category_classifier.py logic) ----------------
train_all = load_instances("train_gold.json")
q_emb_path = f"outputs/queryemb_{tag}_trainall.npy"
if os.path.exists(q_emb_path):
    Qall_np = np.load(q_emb_path).astype(np.float32)
else:
    texts = [r for t in train_all for r in t["reviews"]]
    E = model.encode(texts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    E = E.reshape(len(train_all), 5, -1).mean(axis=1)
    Qall_np = E / np.linalg.norm(E, axis=1, keepdims=True)
    np.save(q_emb_path, Qall_np.astype(np.float16))
Qall = torch.tensor(Qall_np, dtype=torch.float32, device=dev)

cats = sorted({t["category_path"] for t in train_all})
cat2y = {c: i for i, c in enumerate(cats)}
n_cats = len(cats)
known_idx = np.array([id2idx[t["item_id"]] for t in train_all])
known_y = np.array([cat2y[t["category_path"]] for t in train_all])
known_set = set(known_idx.tolist())

tr_idx_q, val_idx_q = split_train_val(list(range(len(train_all))))
tr_idx_q, val_idx_q = np.array(tr_idx_q), np.array(val_idx_q)
# Honest val: at test time the gold is usually NOT a train_gold item, so val must not hand the
# gold its true category for free. Drop val golds from the catalog-side "known" set.
# NOTE: known_y is deliberately NOT rebound -- it doubles as the QUERY-side label array below
# (known_y[tr_idx_q]), and filtering it would silently break the query classifier.
if args.mode == "val":
    keep = ~np.isin(np.arange(len(known_idx)), val_idx_q)
    cat_known_idx, cat_known_y = known_idx[keep], known_y[keep]
    print(f"honest val: dropped {(~keep).sum()} val golds from the known-category set")
else:
    cat_known_idx, cat_known_y = known_idx, known_y


def train_probe(X, y, n_classes, epochs):
    head = torch.nn.Linear(X.shape[1], n_classes).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.probe_lr, weight_decay=1e-4)
    yt = torch.tensor(y, device=dev)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(y), device=dev)
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            loss = F.cross_entropy(head(X[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    return head


print("training catalog classifier (item embedding -> category)...", flush=True)
cat_head = train_probe(D[cat_known_idx], cat_known_y, n_cats, args.probe_epochs)
with torch.no_grad():
    cat_label_full = cat_head(D).argmax(1).cpu().numpy()
cat_label_full[cat_known_idx] = cat_known_y   # ground truth overrides classifier guess where known

print("training query classifier (review embedding -> category, tr-split only)...", flush=True)
q_head_val = train_probe(Qall[tr_idx_q], known_y[tr_idx_q], n_cats, args.probe_epochs)   # for honest val features
if args.mode == "test":
    print("training query classifier on ALL 20,000 (for the final test-time classifier)...", flush=True)
    q_head_test = train_probe(Qall, known_y, n_cats, args.probe_epochs)


def category_features(query_emb, cand, q_head):
    """query_emb: (nq, dim) tensor. cand: (nq, NC) np array of catalog indices.
    Returns (cat_prob, cat_known), each (nq, NC) np arrays."""
    with torch.no_grad():
        probs = F.softmax(q_head(query_emb), dim=1).cpu().numpy()       # (nq, n_cats)
    cand_cat = cat_label_full[cand]                                      # (nq, NC)
    cat_prob = np.take_along_axis(probs, cand_cat, axis=1)
    cat_known = np.isin(cand, cat_known_idx).astype(np.float32)
    return cat_prob.astype(np.float32), cat_known


def build(queries, query_emb_for_cat, q_head):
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
        cand_np = cand.cpu().numpy()
        cp, ck = category_features(query_emb_for_cat[sl], cand_np, q_head)
        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             S.max(1, keepdim=True).values.expand(c, NC), doclen[cand], tlen[cand],
             torch.tensor(cp, device=dev), torch.tensor(ck, device=dev)]
        X.append(torch.stack(f, dim=2).reshape(c * NC, -1).cpu().numpy()); C.append(cand_np)
    return np.concatenate(X)[:, KEEP], np.concatenate(C)


def ranker():
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.trees, learning_rate=args.lr,
                          num_leaves=args.leaves, min_child_samples=args.min_child, importance_type="gain", subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=42, deterministic=True, force_row_wise=True,
                          verbose=-1)


_, val_q = split_train_val(train_all)
Qval = Qall[val_idx_q]           # query embeddings for the honest val split, same order as val_q
# IMPORTANT: the ranker that will make predictions must be trained on features built from the
# SAME query-classifier as whatever features it will be FED at prediction time. For the honest
# val-mode CV, that's q_head_val throughout (CV never touches q_head_test). But for the final
# test-mode ranker, Xv/Cv here must ALSO use q_head_test -- otherwise the ranker learns split
# thresholds calibrated to q_head_val's probability scale, then gets q_head_test's differently-
# calibrated probabilities at test time: a silent train/serve mismatch on exactly the features
# (cat_prob/cat_known) that the model leans on most. (This was a real bug here before: Xv was
# always built with q_head_val even in --mode test, which produced a great CV number and a
# badly broken test submission.)
q_head_for_Xv = q_head_test if args.mode == "test" else q_head_val
Xv, Cv = build(val_q, Qval, q_head_for_Xv)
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
    print(f"LTR+category {args.folds}-fold CV val Recall@10: {r:.4f}   (mpnet 06_ltr.py baseline: 0.6970)")
    with open("outputs/results_log.csv", "a") as f:
        f.write(f"ltr_category_honest,{tag},alpha={args.alpha},ncand={NC},leaves={args.leaves},trees={args.trees},drop={args.drop},val_cv,{r:.4f}\n")
    imp = sorted(zip(ranker().fit(Xv, yv, group=[NC] * nv).feature_importances_.round(0), [FEATS[i] for i in KEEP]), reverse=True)
    print("feature importance:", ", ".join(f"{n}={i}" for i, n in imp))
else:
    m = ranker().fit(Xv, yv, group=[NC] * nv)
    test_q = load_instances("test_queries.json")
    test_texts = [r for q in test_q for r in q["reviews"]]
    E = model.encode(test_texts, batch_size=args.bs, normalize_embeddings=True, show_progress_bar=True)
    E = E.reshape(len(test_q), 5, -1).mean(axis=1)
    Qtest = torch.tensor(E / np.linalg.norm(E, axis=1, keepdims=True), dtype=torch.float32, device=dev)
    Xt, Ct = build(test_q, Qtest, q_head_test)
    sc = m.predict(Xt).reshape(len(test_q), NC)
    top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
    out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
    path = f"outputs/ltr_category_{tag}_submission.csv"
    write_submission(out, test_q, path)
    print("wrote", path)