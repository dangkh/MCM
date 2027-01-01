"""N@1, N@3, N@5, R@3, R@5 and the paired bootstrap test.

    python -m mcm.evaluate outputs/CDs/rerank                  # one run
    python -m mcm.evaluate outputs/CDs/rerank other/run ...    # differences to the first run
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from mcm.data import read_jsonl

METRICS = ("N@1", "N@3", "N@5", "R@3", "R@5")


def rank_by_score(scores: Sequence[float]) -> List[int]:
    """Candidate positions, best first. Ties keep the candidate order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def per_user_metrics(ranks: Sequence[int]) -> np.ndarray:
    k = np.asarray(ranks)
    gain = 1 / np.log2(k + 1)
    return np.stack([gain * (k <= 1), gain * (k <= 3), gain * (k <= 5), k <= 3, k <= 5], 1).astype(float)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, samples: int = 4000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Mean difference a - b and its two-sided p-value, per metric."""
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), (samples, len(d)))
    means = d[idx].mean(1)
    return d.mean(0), np.minimum(1, 2 * np.minimum((means <= 0).mean(0), (means >= 0).mean(0)))


def format_row(name: str, m: np.ndarray, reference: np.ndarray = None) -> str:
    row = f"{name:34s}" + " ".join(f"{x:.3f}" for x in m.mean(0))
    if reference is not None:
        row += "  | diff " + " ".join(f"{d:+.3f}{'*' if p < .05 else ' '}" for d, p in zip(*paired_bootstrap(m, reference)))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories with rankings.jsonl; the first is the reference")
    args = parser.parse_args()
    ranks = [{r["user_id"]: r["target_rank"] for r in read_jsonl(run / "rankings.jsonl")} for run in args.runs]
    users = list(ranks[0])
    if any(set(r) != set(users) for r in ranks):
        raise SystemExit("the runs do not cover the same users")
    metrics = [per_user_metrics([r[u] for u in users]) for r in ranks]
    print(f"{len(users)} users".ljust(34) + " ".join(f"{m:5s}" for m in METRICS) + "  | * = p < .05 vs the first run")
    for i, (run, m) in enumerate(zip(args.runs, metrics)):
        print(format_row(str(run), m, metrics[0] if i else None))


if __name__ == "__main__":
    main()
