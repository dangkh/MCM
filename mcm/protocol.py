"""Evaluation protocol for a new dataset: 1000 users, each with the held-out test item and 19 sampled
negatives in a fixed random order. The released users.json / candidates.json were made with this code.

    python -m mcm.protocol --dataset MyData        # needs items.json, user_sequences.json, user_negatives.json

A user is eligible with at least 3 train items and a title for the last two train items and the test
item. Negatives are the user's own test negatives that have a title; when there are too few, the rest
is drawn from the negatives of all users, weighted by how often an item occurs there.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import random
from collections import Counter
from itertools import accumulate
from pathlib import Path
from typing import Any, Dict, List, Tuple

from mcm.config import ROOT
from mcm.data import read_json, write_json
from mcm.windows import has_title

MIN_TRAIN = 3


def _user_rng(seed: int, user: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{user}|title-safe-v1".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def build_protocol(items: Dict[str, dict], sequences: Dict[str, dict], negatives: Dict[str, dict],
                   n_users: int = 1000, n_candidates: int = 20, seed: int = 42) -> Tuple[List[str], Dict[str, Any]]:
    counts: Counter = Counter()
    for n in negatives.values():
        counts.update({x for x in n["test_neg"] if has_title(items, x)})
    pool = sorted(counts)
    cumulative = list(accumulate(counts[x] for x in pool))

    order = sorted(sequences)
    random.Random(seed).shuffle(order)
    users, candidates = [], {}
    for user in order:
        if len(users) == n_users:
            break
        s = sequences[user]
        train, test = s["train"], s["test"]
        if len(train) < MIN_TRAIN or len(test) != 1 or not all(has_title(items, x) for x in train[-2:] + test):
            continue
        owned = {x for ids in s.values() for x in ids}
        eligible = [x for x in dict.fromkeys(negatives.get(user, {}).get("test_neg", []))
                    if x not in owned and has_title(items, x)]
        used, fill = owned | set(eligible), _user_rng(seed + 93131, user)
        while len(eligible) < n_candidates - 1:
            x = pool[bisect.bisect_right(cumulative, fill.randrange(cumulative[-1]))]
            if x not in used:
                eligible.append(x)
                used.add(x)
        rng = _user_rng(seed, user)
        row = rng.sample(eligible, n_candidates - 1) + test
        rng.shuffle(row)
        users.append(user)
        candidates[user] = {"target": test, "candidates": row}
    if len(users) < n_users:
        raise ValueError(f"only {len(users)} eligible users")
    return users, candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--users", type=int, default=1000)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    d = args.data_root / args.dataset
    if (d / "users.json").exists():
        raise SystemExit(f"{d / 'users.json'} exists; delete it to make a new protocol")
    users, candidates = build_protocol(read_json(d / "items.json"), read_json(d / "user_sequences.json"),
                                       read_json(d / "user_negatives.json"), args.users)
    write_json(d / "users.json", users, indent=0)
    write_json(d / "candidates.json", candidates)
    print(f"{args.dataset}: {len(users)} users with {len(candidates[users[0]]['candidates'])} candidates")


if __name__ == "__main__":
    main()
