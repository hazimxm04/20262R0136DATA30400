"""One-off diagnostic: is there category information anywhere in the provided data that the
pipeline (01-09) has never used? Checks three things:
  1. catalog.json raw keys -- does any item have a category/categories/main_category field
     that load_catalog() in common.py is silently dropping?
  2. train_gold.json / test_queries.json raw keys -- is there a category_path (or similar) on
     the QUERY side? If so, that's an even bigger deal: it tells you the hidden product's
     category directly, with no retrieval needed to get it.
  3. category_taxonomy.txt -- what does it actually contain, and how would you join it to
     whatever key you find in (1)/(2)?
No model, no GPU -- this is pure data inspection, seconds to run.
  python src/00_check_category.py
"""
import json, os
from common import DATA_DIR

def raw_keys(obj):
    if isinstance(obj, dict):
        return set(obj.keys())
    return set()

for name in ["catalog.json", "train_gold.json", "test_queries.json"]:
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        print(f"{name}: NOT FOUND at {path}")
        continue
    raw = json.load(open(path, encoding="utf-8"))
    items = list(raw.values()) if isinstance(raw, dict) else raw
    sample = items[0]
    keys = raw_keys(sample)
    cat_like = [k for k in keys if "categ" in k.lower() or "main_cat" in k.lower() or k.lower() == "genre"]
    print(f"\n== {name} ({len(items)} items) ==")
    print("all top-level keys:", sorted(keys))
    print("category-looking keys:", cat_like if cat_like else "(none found)")
    for k in cat_like:
        print(f"  sample value of '{k}':", json.dumps(sample[k], ensure_ascii=False)[:300])
    # scan a larger sample for keys that only show up sometimes (sparse fields)
    all_keys = set()
    for it in items[:500]:
        all_keys |= raw_keys(it)
    extra = all_keys - keys
    if extra:
        print("additional keys seen in first 500 items but not in item[0]:", sorted(extra))

tax_path = os.path.join(DATA_DIR, "category_taxonomy.txt")
if os.path.exists(tax_path):
    txt = open(tax_path, encoding="utf-8").read()
    lines = txt.splitlines()
    print(f"\n== category_taxonomy.txt ==")
    print(f"{len(lines)} lines, {len(txt)} chars total")
    print("first 10 lines:")
    for l in lines[:10]:
        print(" ", l[:200])
else:
    print("\ncategory_taxonomy.txt: NOT FOUND")
