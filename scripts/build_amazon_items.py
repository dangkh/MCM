"""Build data/<dataset>/items.json for CDs, Video_Games or Books from the public Amazon metadata.

    bash scripts/download_raw.sh CDs && python scripts/build_amazon_items.py CDs

Keeps title, category and description of the items that occur in the released splits. CDs uses the 2023
metadata (the only version with a full category path for these items), the other two the 2018 metadata.
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mcm.data import read_json, write_json  # noqa: E402

# dataset: (raw file, id field, category field)
SOURCES = {"CDs": ("meta_CDs_and_Vinyl.jsonl.gz", "parent_asin", "categories"),
           "Video_Games": ("meta_Video_Games.json.gz", "asin", "main_cat"),
           "Books": ("meta_Books.json.gz", "asin", "main_cat")}


def main():
    name = sys.argv[1] if len(sys.argv) == 2 else ""
    if name not in SOURCES:
        raise SystemExit(__doc__)
    file, id_field, category_field = SOURCES[name]
    d = ROOT / "data" / name
    wanted = {x for split in ("user_sequences.json", "user_negatives.json")
              for parts in read_json(d / split).values() for ids in parts.values() for x in ids}
    wanted |= {x for row in read_json(d / "candidates.json").values() for x in row["candidates"]}
    items = {}
    with gzip.open(d / "raw" / file, "rt", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get(id_field) in wanted:
                items[m[id_field]] = {"title": m["title"], "main_cat": m[category_field], "description": m["description"]}
    write_json(d / "items.json", {x: items[x] for x in sorted(items)})
    print(f"{name}: metadata for {len(items)} of {len(wanted)} items")      # the rest has no public metadata


if __name__ == "__main__":
    main()
