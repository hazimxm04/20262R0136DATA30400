"""Cross-fit the encoder so the LTR reranker can train on all 20,000 labelled instances
instead of only the 2,000 held-out validation queries.

Why: 06_ltr.py trains on val only, because the main encoder (outputs/..._best) was trained
on the other 18,000 instances and its scores there are inflated. Here we instead train K
small encoders, each holding out one fold, so every training instance gets an honest
("out-of-fold") dense score from an encoder that never saw it. The final LTR trains on the
union of all K folds (20,000 queries, 10x more than 06_ltr.py).
Test-time predictions still use the single full-data encoder (outputs/..._best, trained on
all 20,000), since for the real test set there is nothing to leak.

Cost: trains K bi-encoders (K x --epochs each, smaller than the main 6-epoch run) plus
K catalog re-encodings. On an L4 GPU, K=5 at --epochs 3 takes roughly 60-90 minutes total.

Usage:
  python src/08_crossfit_ltr.py                      # real run (folds=5, epochs=3 each)
  python src/08_crossfit_ltr.py --smoke               # ~2 min bug check on a tiny subset
Writes outputs/crossfit_ltr_<test_tag>_submission.csv and logs to outputs/results_log.csv.
"""
import argparse, os, random, time
import numpy as np
import torch, torch.nn.functional as F
import bm25s, Stemmer, lightgbm as lgb
from transformers import AutoModel, AutoTokenizer
from common import *

p = argparse.ArgumentParser()
p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
p.add_argument("--test_model", default="outputs/ft_all-MiniLM-L6-v2_lr2e-05_ep6_bs128_best",
                help="the already-trained full-data encoder, used only to build TEST features")
p.add_argument("--folds", type=int, default=5, help="encoder cross-fit folds")
p.add_argument("--epochs", type=int, default=3, help="epochs per fold encoder (kept short on purpose)")
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--max_len", type=int, default=256)
p.add_argument("--scale", type=float, default=20.0)
p.add_argument("--alpha", type=float, default=0.8)
p.add_argument("--ncand", type=int, default=100)
p.add_argument("--topk", type=int, default=300)
p.add_argument("--leaves", type=int, default=7)
p.add_argument("--trees", type=int, default=100)
p.add_argument("--min_child", type=int, default=50)
p.add_argument("--drop", default="doclen,titlelen")
p.add_argument("--eval_folds", type=int, default=5, help="folds for the final LTR's own CV report")
p.add_argument("--smoke", action="store_true")
args = p.parse_args()
set_seed()
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
os.makedirs("outputs", exist_ok=True)
print("device:", dev, flush=True)

# ---------------- shared data / BM25 (does not depend on the encoder) ----------------
cat = load_catalog()
ids = list(cat.keys()); id2idx = {i: n for n, i in enumerate(ids)}
N = len(ids); fields = ("title", "store", "features", "description")
K = min(args.topk, N); NC = min(args.ncand, N)
all_tr = load_instances("train_gold.json")
if args.smoke:
    all_tr = all_tr[:400]
    args.epochs, args.folds, args.eval_folds = 1, 2, 2
n = len(all_tr)
doc_texts = [". ".join(str(cat[i][f]) for f in fields if str(cat[i][f]).strip()) for i in ids]
doc_of = dict(zip(ids, doc_texts))
stemmer = Stemmer.Stemmer("english")
bm_full = bm25s.BM25(k1=3.0, b=1.0)
bm_full.index(bm25s.tokenize([" ".join(str(cat[i][f]) for f in fields) for i in ids], stopwords="en", stemmer=stemmer))
bm_title = bm25s.BM25(k1=1.5, b=0.75)
bm_title.index(bm25s.tokenize([str(cat[i]["title"]) for i in ids], stopwords="en", stemmer=stemmer))

FEATS = ["cos", "cos_mean_rev", "cos_min_rev", "cos_max_rev", "cos_std_rev", "cos_gap", "q_maxcos", "bm25", "bm25_n",
         "bm25_title", "dense_n", "fused", "fused_pos", "bm25_rank", "dense_rank", "doclen", "titlelen"]
KEEP = [i for i, f in enumerate(FEATS) if f not in set(args.drop.split(","))]
doclen_t = torch.tensor([np.log1p(len(str(cat[i]["description"])) + len(str(cat[i]["features"]))) for i in ids],
                        dtype=torch.float32, device=dev)
tlen_t = torch.tensor([np.log1p(len(str(cat[i]["title"]))) for i in ids], dtype=torch.float32, device=dev)


def rank(x):
    return (-x).argsort(1).argsort(1).float()


def bm25_scores(queries):
    qtext = [" ".join(q["reviews"]) for q in queries]
    bi, bs_ = bm_full.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    ti, ts_ = bm_title.retrieve(bm25s.tokenize(qtext, stopwords="en", stemmer=stemmer), k=K)
    return [torch.tensor(np.asarray(a), device=dev) for a in (bi, bs_, ti, ts_)]


def build_features(model, tok, queries, bs=128, max_len=256):
    """Candidate + feature matrix for `queries`, using an already-loaded model/tokenizer."""
    model.eval()

    @torch.no_grad()
    def encode(texts):
        out = []
        for s in range(0, len(texts), bs):
            b = tok(texts[s:s + bs], padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt").to(dev)
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(F.normalize(e.float(), dim=-1))
        return torch.cat(out)

    D = encode(doc_texts)
    nq = len(queries)
    E = encode([r for q in queries for r in q["reviews"]]).view(nq, 5, -1)
    Em = F.normalize(E.mean(1), dim=-1)
    bi, bsv, ti, tsv = bm25_scores(queries)
    X, C = [], []
    for s in range(0, nq, 256):
        sl = slice(s, s + 256)
        S = Em[sl] @ D.T
        c = S.size(0); rows = torch.arange(c, device=dev).unsqueeze(1)
        v = S.topk(K, dim=1).values
        d_n = ((S - v[:, -1:]) / (v[:, :1] - v[:, -1:] + 1e-6)).clamp(min=0)
        b_raw = torch.zeros_like(S); b_raw[rows, bi[sl]] = bsv[sl]
        bn = (bsv[sl] - bsv[sl][:, -1:]) / (bsv[sl][:, :1] - bsv[sl][:, -1:] + 1e-6)
        b_n = torch.zeros_like(S); b_n[rows, bi[sl]] = bn
        t_raw = torch.zeros_like(S); t_raw[rows, ti[sl]] = tsv[sl]
        fused = args.alpha * d_n + (1 - args.alpha) * b_n
        fv, cand = fused.topk(NC, dim=1)
        g = lambda M: M.gather(1, cand)
        cos = g(S)
        rc = torch.einsum("crd,cnd->cnr", E[sl], D[cand])
        f = [cos, rc.mean(2), rc.min(2).values, rc.max(2).values, rc.std(2),
             cos - cos.max(1, keepdim=True).values, S.max(1, keepdim=True).values.expand(c, NC),
             g(b_raw), g(b_n), g(t_raw), g(d_n), fv,
             torch.arange(NC, device=dev).float().expand(c, NC), rank(g(b_raw)), rank(cos),
             doclen_t[cand], tlen_t[cand]]
        X.append(torch.stack(f, dim=2).reshape(c * NC, -1).cpu().numpy())
        C.append(cand.cpu().numpy())
    return np.concatenate(X)[:, KEEP], np.concatenate(C)


def train_fold_encoder(fold_tr):
    """Mirrors 04_finetune.py's loop (in-batch negatives), no eval during training, fixed epochs."""
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(dev)

    def embed(texts):
        b = tok(texts, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            h = model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return F.normalize(e.float(), dim=-1)

    bs = min(args.bs, len(fold_tr))
    steps_per_epoch = 5 * (len(fold_tr) // bs)
    total_steps = max(1, steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.1 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total_steps - s) / max(1, total_steps - warm))))
    rng = random.Random(SEED)
    review_order = [rng.sample(range(5), 5) for _ in fold_tr]
    step, t0 = 0, time.time()
    for ep in range(1, args.epochs + 1):
        for k in range(5):
            order = list(range(len(fold_tr)))
            rng.shuffle(order)
            for s in range(len(fold_tr) // bs):
                model.train()
                batch = order[s * bs:(s + 1) * bs]
                q_txt = [fold_tr[i]["reviews"][review_order[i][k]] for i in batch]
                d_txt = [doc_of[fold_tr[i]["item_id"]] for i in batch]
                q, d = embed(q_txt), embed(d_txt)
                labels = torch.arange(len(batch), device=dev)
                logits = q @ d.T * args.scale
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); step += 1
                if step % 100 == 0:
                    print(f"    step {step}/{total_steps} loss {loss.item():.4f} "
                          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return model, tok


def ranker():
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=args.trees, learning_rate=0.05,
                          num_leaves=args.leaves, min_child_samples=args.min_child, importance_type="gain",
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                          deterministic=True, force_row_wise=True, verbose=-1)


# ---------------- cross-fit: train K encoders, build honest features for all 20,000 ----------------
rng0 = random.Random(SEED)
perm = list(range(n)); rng0.shuffle(perm)
fold_of = [0] * n
for i, idx in enumerate(perm):
    fold_of[idx] = i % args.folds

X_all = np.zeros((n * NC, len(KEEP)), dtype=np.float32)
C_all = np.zeros((n, NC), dtype=np.int64)
gold_all = np.array([id2idx[q["item_id"]] for q in all_tr])

t00 = time.time()
for f in range(args.folds):
    held_idx = [i for i in range(n) if fold_of[i] == f]
    train_idx = [i for i in range(n) if fold_of[i] != f]
    print(f"[fold {f+1}/{args.folds}] train {len(train_idx)}, held-out {len(held_idx)} "
          f"({(time.time() - t00) / 60:.1f} min elapsed)", flush=True)
    model, tok = train_fold_encoder([all_tr[i] for i in train_idx])
    Xf, Cf = build_features(model, tok, [all_tr[i] for i in held_idx], bs=args.bs, max_len=args.max_len)
    for j, i in enumerate(held_idx):
        X_all[i * NC:(i + 1) * NC] = Xf[j * NC:(j + 1) * NC]
        C_all[i] = Cf[j]
    del model, tok
    torch.cuda.empty_cache() if dev == "cuda" else None

print(f"cross-fit features built in {(time.time() - t00) / 60:.1f} min total", flush=True)
cand_recall = (C_all == gold_all[:, None]).any(1).mean()
y_all = (C_all == gold_all[:, None]).astype(int).reshape(-1)
print(f"candidate recall@{NC} over all {n} training queries: {cand_recall:.4f}")

# honest CV estimate of the LTR trained this way (held out by a DIFFERENT split than the encoder folds)
ep = random.Random(SEED + 1).permutation(n) if False else np.random.RandomState(SEED + 1).permutation(n)
hit = np.zeros(n, dtype=bool)
for k in range(args.eval_folds):
    te = ep[k::args.eval_folds]; tro = np.setdiff1d(ep, te)
    rows = lambda qs: (qs[:, None] * NC + np.arange(NC)).reshape(-1)
    m = ranker().fit(X_all[rows(tro)], y_all[rows(tro)], group=[NC] * len(tro))
    sc = m.predict(X_all[rows(te)]).reshape(len(te), NC)
    top = np.take_along_axis(C_all[te], np.argsort(-sc, axis=1)[:, :10], axis=1)
    hit[te] = (top == gold_all[te][:, None]).any(1)
r = hit.mean()
print(f"cross-fit LTR {args.eval_folds}-fold CV Recall@10 over all {n} queries: {r:.4f}  "
      f"(06_ltr.py's 2,000-query CV was 0.6375)")
with open("outputs/results_log.csv", "a") as f:
    f.write(f"crossfit_ltr,{args.model.split('/')[-1]},folds={args.folds},n={n},cv,{r:.4f}\n")

# ---------------- final ranker on ALL 20,000, test predictions from the full-data encoder ----------------
final_ranker = ranker().fit(X_all, y_all, group=[NC] * n)

test_model = AutoModel.from_pretrained(args.test_model).to(dev)
test_tok = AutoTokenizer.from_pretrained(args.test_model)
test_q = load_instances("test_queries.json")
Xt, Ct = build_features(test_model, test_tok, test_q, bs=args.bs, max_len=args.max_len)
sc = final_ranker.predict(Xt).reshape(len(test_q), NC)
top = np.take_along_axis(Ct, np.argsort(-sc, axis=1)[:, :10], axis=1)
out = {q["query_id"]: [ids[j] for j in row] for q, row in zip(test_q, top)}
tag = args.test_model.rstrip("/").split("/")[-1]
path = f"outputs/crossfit_ltr_{tag}_submission.csv"
write_submission(out, test_q, path)
print("wrote", path)
