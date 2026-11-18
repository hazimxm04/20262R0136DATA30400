"""Print the data schema and basic stats. Run first: python src/01_explore.py"""
import json, os, collections
from common import *

for name in ["catalog.json", "train_gold.json", "test_queries.json"]:
    raw = load_json(name)
    print(f"\n== {name}: type={type(raw).__name__}, n={len(raw)}")
    sample = raw[0] if isinstance(raw, list) else next(iter(raw.items()))
    print(json.dumps(sample, ensure_ascii=False, indent=1)[:1200])

cat = load_catalog()
for field in ["title", "store", "features", "description"]:
    empty = sum(1 for m in cat.values() if not str(m[field]).strip())
    print(f"catalog empty {field}: {empty / len(cat):.1%}")

train = load_instances("train_gold.json")
test = load_instances("test_queries.json")
print("\nreviews per instance:", collections.Counter(len(t["reviews"]) for t in train))
lens = [len(" ".join(t["reviews"]).split()) for t in train]
print("words per instance (mean/max):", sum(lens) / len(lens), max(lens))
print("train gold ids in catalog:", sum(t["item_id"] in cat for t in train) / len(train))
print("distinct gold products in train:", len({t["item_id"] for t in train}))
if "category_path" in train[0]:
    print("example category_path:", train[0]["category_path"])
print("\nexample instance reviews:")
for r in train[0]["reviews"]:
    print(" -", r[:200])
print("gold product:", cat[train[0]["item_id"]]["title"])
if os.path.exists(os.path.join(DATA_DIR, "category_taxonomy.txt")):
    print(open(os.path.join(DATA_DIR, "category_taxonomy.txt")).read()[:300])
