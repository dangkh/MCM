"""Build Movies or Goodreads from the raw files: items, sequences and negatives.

    bash scripts/download_raw.sh Movies && python scripts/build_movies_goodreads.py Movies

Movies     Amazon Movies & TV 2018, 5-core; items with a title, in review-time order
Goodreads  comics & graphic novels; books marked as read, in reading-date order, iterative 5-core
Both       5000 sampled users with at least 10 distinct items; the last item is the test item, the one before it
           the validation item; 19 validation and 19 test negatives sampled from all items of eligible users
"""
import gzip
import html
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mcm.data import write_json  # noqa: E402

N_USERS, MIN_ITEMS, NEGATIVES, SEED = 5000, 10, 19, 42
# Category nodes that name a studio, a format or a shop section instead of a genre.
NOT_A_GENRE = re.compile(
    r"genre for featured|studio specials|boxed sets|independently distributed|blu-ray|fully loaded|home entertainment|"
    r"^all .*titles$|^bbc$|pictures|paramount|warner|universal|sony|fox|lionsgate|mgm|disney|criterion|^movies$|^general$|"
    r"^dvd|^prime video|featured|specialty stores|custom stores|^4k|^hd dvd|^vhs|^\$|under \$|^new releases|^best sellers|deals",
    re.I)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def movies(raw):
    meta = {}
    for m in rows(raw / "meta_Movies_and_TV.json.gz"):
        asin, title = m.get("asin"), html.unescape(str(m.get("title") or "")).strip()
        if not asin or asin in meta:
            continue
        if "<" in title or len(title) > 250 or "getTime" in title:      # page markup instead of a title
            title = ""
        category = [html.unescape(x) for x in (m.get("category") or []) if isinstance(x, str)]
        meta[asin] = {"title": title,
                      "main_cat": category[:1] + [c for c in category[1:] if not NOT_A_GENRE.search(c.strip())],
                      "description": [html.unescape(x) for x in (m.get("description") or []) if isinstance(x, str)],
                      "brand": html.unescape(str(m.get("brand") or "")).strip()}
    events = defaultdict(list)
    for k, r in enumerate(rows(raw / "Movies_and_TV_5.json.gz")):
        if meta.get(r["asin"], {}).get("title"):
            events[r["reviewerID"]].append((int(r.get("unixReviewTime") or 0), k, r["asin"]))
    sequences = {u: list(dict.fromkeys(a for _, _, a in sorted(e))) for u, e in events.items()}
    sequences = {u: s for u, s in sequences.items() if len(s) >= MIN_ITEMS}
    return meta, sequences, sorted({a for s in sequences.values() for a in s})


def goodreads(raw):
    genres = {str(r["book_id"]): [g for g, _ in sorted(r["genres"].items(), key=lambda x: -x[1])]
              for r in rows(raw / "goodreads_book_genres_initial.json.gz") if r["genres"]}
    meta = {}
    for m in rows(raw / "goodreads_books_comics_graphic.json.gz"):
        book, title = str(m["book_id"]), html.unescape(str(m.get("title") or m.get("title_without_series") or "")).strip()
        if not title:
            continue
        authors = [str(a["author_id"]) for a in (m.get("authors") or []) if a.get("author_id")]
        description = html.unescape(str(m.get("description") or "")).strip()
        labels = genres.get(book, [])
        meta[book] = {"title": title,       # "comics, graphic" is on every book of this subset: dropped unless alone
                      "main_cat": ["Books"] + ([g for g in labels if g != "comics, graphic"] or labels),
                      "description": [description] if description else [],
                      "brand": f"author_{authors[0]}" if authors else ""}

    def read_time(r):
        for key in ("read_at", "date_added"):
            try:
                return datetime.strptime(r.get(key) or "", "%a %b %d %H:%M:%S %z %Y").timestamp()
            except ValueError:
                continue
        return None

    events = defaultdict(dict)
    for k, r in enumerate(rows(raw / "goodreads_interactions_comics_graphic.json.gz")):
        if r.get("is_read"):
            book, t = str(r["book_id"]), read_time(r)
            if book in meta and t is not None and book not in events[r["user_id"]]:
                events[r["user_id"]][book] = (t, k)
    while True:     # iterative 5-core
        count = Counter(b for e in events.values() for b in e)
        events = {u: {b: x for b, x in e.items() if count[b] >= 5} for u, e in events.items()}
        events = {u: e for u, e in events.items() if len(e) >= 5}
        count = Counter(b for e in events.values() for b in e)
        if all(c >= 5 for c in count.values()):
            break
    sequences = {u: [b for b, _ in sorted(e.items(), key=lambda x: x[1])] for u, e in events.items() if len(e) >= MIN_ITEMS}
    return meta, sequences, sorted(count)


def main():
    name = sys.argv[1] if len(sys.argv) == 2 else ""
    if name not in ("Movies", "Goodreads"):
        raise SystemExit(__doc__)
    out = ROOT / "data" / name
    meta, full, pool = {"Movies": movies, "Goodreads": goodreads}[name](out / "raw")
    users = random.Random(SEED).sample(sorted(full), min(N_USERS, len(full)))
    rng, sequences, negatives = random.Random(SEED), {}, {}
    for u in users:
        s, drawn = full[u], []
        while len(drawn) < 2 * NEGATIVES:
            x = rng.choice(pool)
            if x not in s and x not in drawn:
                drawn.append(x)
        sequences[u] = {"train": s[:-2], "val": [s[-2]], "test": [s[-1]]}
        negatives[u] = {"val_neg": drawn[:NEGATIVES], "test_neg": drawn[NEGATIVES:]}
    used = {x for part in (sequences, negatives) for v in part.values() for ids in v.values() for x in ids}
    write_json(out / "items.json", {x: meta[x] for x in sorted(used)})
    for file, obj in (("user_sequences.json.gz", sequences), ("user_negatives.json.gz", negatives)):
        if not (out / file).exists():       # the released splits are kept
            write_json(out / file, obj)
    print(f"{name}: {len(users)} users, {len(used)} items")


if __name__ == "__main__":
    main()
