"""MCM scorer: ranks each user's candidates with a plain sum of three kinds of scores.

    score = relational + semantic(local) + semantic(global) + collaborative(local) + collaborative(global)

    python -m mcm.scorer --dataset CDs                 # settings selected in configs/CDs.yaml
    python -m mcm.scorer --dataset CDs --search        # select (K, M, alpha, soft) again on validation windows
    python -m mcm.scorer --dataset CDs --grouping pooled|random --out outputs/CDs_pooled

Writes <out>/scores.npz (every term for every user and candidate) and prints the metrics.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from mcm.config import ROOT
from mcm.data import Dataset, read_json
from mcm.embeddings import embed_items, encode
from mcm.evaluate import METRICS, format_row, per_user_metrics, rank_by_score
from mcm.memory import (CollaborativeMemory, Example, Groups, PooledGroups, RandomGroups, SemanticScore, Setting,
                        centred_similarity, cluster_items)
from mcm.preferences import SCOPES, load_preferences, preference_text
from mcm.relational import NEGATIVES, AttributeFeatures, EmbeddingFeatures, RelationalMemory
from mcm.windows import make_windows

TERMS = ("relational", "semantic_local", "semantic_global", "collaborative_local", "collaborative_global")
VALIDATION_WINDOWS = 3      # the last windows of every user


def build_examples(data: Dataset, windows: Dict[str, list]) -> List[Example]:
    """One example per window that is followed by a train item. Negatives come from the validation negatives."""
    pool = [x for n in data.negatives.values() for x in n["val_neg"] if x in data.items]
    examples: List[Example] = []
    for user in data.users:
        train, owned = data.train(user), data.owned(user)
        rng = np.random.default_rng([31, len(examples)])
        for j, window in enumerate(windows[user]):
            if window.end >= len(train):
                continue
            negatives: List[str] = []
            while len(negatives) < NEGATIVES:
                x = pool[rng.integers(len(pool))]
                if x not in owned and x not in negatives:
                    negatives.append(x)
            history = train[max(0, window.end - data.cfg["history_size"]):window.end]
            examples.append(Example(user, j, history, [train[window.end]] + negatives))
    return examples


def validation_metric(scores: List[np.ndarray]) -> float:
    """Mean of N@1 and N@5; the positive is the first item and ties count against it."""
    s = np.asarray(scores)
    rank = 1 + (s[:, 1:] >= s[:, :1]).sum(1)
    gain = 1 / np.log2(rank + 1)
    return float(((rank <= 1) * gain + (rank <= 5) * gain).mean() / 2)


class Scorer:
    def __init__(self, data: Dataset, preference_root: Path = None, cache: Path = None, grouping: str = "semantic"):
        self.data, self.cfg, self.grouping, self.preference_root = data, data.cfg, grouping, preference_root
        self.windows = {u: make_windows(data.train(u), data.items, self.cfg["history_size"], self.cfg["window_size"])
                        for u in data.users}
        self.examples = build_examples(data, self.windows)
        needed = {x for e in self.examples for x in e.items} | {x for u in data.users for x in data.candidates[u]}
        extra = data.dir / "item_cluster_ids.json.gz"      # items the clusters of the paper were fitted on
        if extra.exists():
            needed |= set(read_json(extra))
        if self.cfg["relational"]["features"] == "embedding":
            every = {x for u in data.users for x in data.owned(u)} | needed \
                | {x for n in data.negatives.values() for ids in n.values() for x in ids}
            embeddings = embed_items(data, (x for x in every if x in data.items), cache)
            self.item_embedding = {x: embeddings[x] for x in needed if x in embeddings}
            features = EmbeddingFeatures(data.items, embeddings)
        else:
            self.item_embedding = embed_items(data, needed, cache)
            features = AttributeFeatures(data.items, self.cfg["kind"])
        self._zero = np.zeros_like(next(iter(self.item_embedding.values())))
        self.relational = RelationalMemory(data, features, self.cfg["relational"]["gamma"], self.cfg["seed"])
        self._item_clusters: Dict[int, Dict[str, int]] = {}
        print(f"[scorer] {data.name}: {len(data.users)} users, {self.relational.n_windows} relational windows, "
              f"{len(self.examples)} preference windows, {len(self.item_embedding)} item embeddings", flush=True)

    def _items(self, item_ids: List[str]) -> np.ndarray:
        return np.stack([self.item_embedding.get(x, self._zero) for x in item_ids])

    def item_clusters(self, M: int) -> Dict[str, int]:
        if M not in self._item_clusters:
            self._item_clusters[M] = cluster_items(self.item_embedding, M)
        return self._item_clusters[M]

    def _preferences(self, scope: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Preference embeddings of every example, and of the latest window of every user."""
        rows = load_preferences(self.data.name, scope, self.preference_root)
        keys = [(u, j) for u in sorted(self.data.users) for j in range(len(self.windows[u]))]
        missing = [k for k in keys if k not in rows]
        if missing:
            raise ValueError(f"{len(missing)} {scope} preferences are missing, first: {missing[0]}")
        emb = dict(zip(keys, encode([preference_text(rows[k]) for k in keys], self.cfg["models"]["embedding"])))
        return (np.array([emb[(e.user, e.window)] for e in self.examples]),
                {u: emb[(u, len(self.windows[u]) - 1)] for u in self.data.users})

    def _groups(self, preferences: np.ndarray, K: int):
        if self.grouping == "pooled":
            return PooledGroups(preferences)
        groups = Groups(preferences, K, self.cfg["collaborative"]["tau"], self.cfg["collaborative"]["top_groups"])
        return RandomGroups(groups) if self.grouping == "random" else groups

    def _search(self, scope: str, preferences: np.ndarray, similarities: List[np.ndarray]) -> Setting:
        """Learn on the earlier windows of every user, select on the last three."""
        by_user = defaultdict(list)
        for i, e in enumerate(self.examples):
            by_user[e.user].append(i)
        val = sorted(i for ids in by_user.values() for i in ids[-VALIDATION_WINDOWS:])
        fit = sorted(set(range(len(self.examples))) - set(val))
        semantic = SemanticScore([similarities[i] for i in fit])
        base = {}
        for i in val:
            e = self.examples[i]
            base[i] = self.relational.score(e.user, self.relational.featurize(e.history, e.items)) + semantic(similarities[i])
        grid, results = self.cfg["collaborative"]["grid"], {}
        fit_examples = [self.examples[i] for i in fit]
        groups = {K: self._groups(preferences[fit], K) for K in grid["K"]}
        for setting in map(Setting._make, product(grid["K"], grid["M"], grid["alpha"], grid["soft"])):
            memory = CollaborativeMemory(fit_examples, groups[setting.K], self.item_clusters(setting.M), setting)
            results[setting] = validation_metric(
                [base[i] + memory.score(self.examples[i].user, preferences[i], self.examples[i].items) for i in val])
        best = max(results, key=results.get)
        print(f"[search] {scope}: {len(val)} validation windows, without collaborative memory "
              f"{validation_metric(list(base.values())):.4f}, best {results[best]:.4f} with {best}", flush=True)
        return best

    def score(self, search: bool = False) -> Dict[str, np.ndarray]:
        """{term: array (users, candidates)}. Everything is learned on all windows of the memory users."""
        data, terms = self.data, {}
        terms["relational"] = np.array([self.relational.score(u, self.relational.featurize(data.train(u), data.candidates[u]))
                                        for u in data.users])
        for scope in SCOPES:
            preferences, latest = self._preferences(scope)
            similarities = [centred_similarity(p, self._items(e.items)) for p, e in zip(preferences, self.examples)]
            setting = self._search(scope, preferences, similarities) if search \
                else Setting(**self.cfg["collaborative"]["selected"][scope])
            semantic = SemanticScore(similarities)
            memory = CollaborativeMemory(self.examples, self._groups(preferences, setting.K),
                                         self.item_clusters(setting.M), setting)
            terms[f"semantic_{scope}"] = np.array(
                [semantic(centred_similarity(latest[u], self._items(data.candidates[u]))) for u in data.users])
            terms[f"collaborative_{scope}"] = np.array(
                [memory.score(u, latest[u], data.candidates[u]) for u in data.users])
            print(f"[scorer] {scope}: {setting}", flush=True)
        return terms


def combine(terms: Dict[str, np.ndarray]) -> np.ndarray:
    """Plain sum of the terms, rounded so that the ranking does not depend on floating-point noise."""
    return np.round(sum(terms[t] for t in TERMS if t in terms), 6)


def target_ranks(data: Dataset, scores: np.ndarray) -> List[int]:
    return [rank_by_score(s).index(data.candidates[u].index(data.target[u])) + 1 for u, s in zip(data.users, scores)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--search", action="store_true", help="select (K, M, alpha, soft) on validation windows")
    parser.add_argument("--grouping", choices=("semantic", "pooled", "random"), default="semantic",
                        help="how the collaborative memory groups the windows (pooled and random are ablations)")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--preference-root", type=Path)
    parser.add_argument("--out", type=Path, help="default: outputs/<dataset>")
    args = parser.parse_args()
    data, out = Dataset(args.dataset, args.data_root), args.out or ROOT / "outputs" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    scorer = Scorer(data, args.preference_root, ROOT / "cache" / f"{args.dataset}_items.npz", args.grouping)
    terms = scorer.score(args.search)
    np.savez(out / "scores.npz", users=np.array(data.users), **terms)

    print("scorer".ljust(34) + " ".join(f"{m:5s}" for m in METRICS))
    print(format_row("relational only", per_user_metrics(target_ranks(data, terms["relational"]))))
    print(format_row("MCM", per_user_metrics(target_ranks(data, combine(terms)))))


if __name__ == "__main__":
    main()
