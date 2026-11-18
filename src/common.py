"""Shared helpers: seeding, data loading, Recall@10."""
import json, random, os, re, csv
import numpy as np

SEED = 42
DATA_DIR = os.environ.get("DATA_DIR", "data")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_json(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as f:
        return json.load(f)


_VID = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_BR = re.compile(r"<br\s*/?>", re.I)


def clean(t):
    """Strip video-id markers and html line breaks from a review."""
    return " ".join(_BR.sub(" ", _VID.sub(" ", t)).split())


def _as_text(x):
    """A review may be a plain string or a dict; return text only."""
    if isinstance(x, str):
        return clean(x)
    if isinstance(x, dict):
        for k in ("text", "review", "review_text", "body"):
            if k in x:
                return clean(str(x[k]))
        return " ".join(str(v) for v in x.values())
    return str(x)


def load_catalog():
    """-> dict item_id -> dict(title, store, features, description) as strings."""
    raw = load_json("catalog.json")
    items = raw.values() if isinstance(raw, dict) and "item_id" not in raw else raw
    cat = {}
    for m in items:
        feats = m.get("features") or ""
        if isinstance(feats, list):
            feats = " ".join(map(str, feats))
        desc = m.get("description") or ""
        if isinstance(desc, list):
            desc = " ".join(map(str, desc))
        cat[m["item_id"]] = dict(title=m.get("title") or "", store=m.get("store") or "",
                                 features=feats, description=desc)
    return cat


def load_instances(name):
    """-> list of dict(query_id, reviews: list[str], item_id?, category_path?)."""
    raw = load_json(name)
    out = []
    for q in raw:
        revs = q.get("reviews")
        if revs is None:  # fall back to review_1..review_5 style keys
            revs = [v for k, v in sorted(q.items()) if k.startswith("review")]
        q = dict(q)
        q["reviews"] = [_as_text(r) for r in revs]
        out.append(q)
    return out


def recall_at_k(preds, golds, k=10):
    """preds: list of ranked id lists; golds: list of true ids."""
    hits = sum(g in p[:k] for p, g in zip(preds, golds))
    return hits / len(golds)


def split_train_val(instances, val_frac=0.1):
    """Fixed split of train_gold for local evaluation."""
    rng = random.Random(SEED)
    idx = list(range(len(instances)))
    rng.shuffle(idx)
    n_val = int(len(idx) * val_frac)
    val = [instances[i] for i in idx[:n_val]]
    tr = [instances[i] for i in idx[n_val:]]
    return tr, val


def write_submission(pred_dict, test_instances, path):
    """Kaggle format: query_id,item_id_1..item_id_10, rows in test order."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, 11)])
        for q in test_instances:
            ids = pred_dict[q["query_id"]]
            assert len(ids) == 10 and len(set(ids)) == 10
            w.writerow([q["query_id"]] + list(ids))
