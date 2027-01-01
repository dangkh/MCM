"""Item-History Relational Memory.

Every (history, item) pair is described by a feature vector that says how the item relates to the
earlier items, not what the item is. The memory stores the feature statistics of the true next
items and of sampled negatives over the windows of all memory users. A candidate is scored by the
log-likelihood ratio of the two. The target user's own windows are always left out.

Two feature sets:
  attributes   for each aspect (creator, genre, ...): is it shared with the latest / a recent / an
               earlier item, shared with several items, or new to the history (binary, Bernoulli model)
  embedding    title-embedding similarities to parts of the history, and same series (real-valued,
               Gaussian model); for datasets without usable attributes
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from mcm.attributes import ASPECTS, describe, values
from mcm.data import Dataset

RECENCY = ("latest", "recent", "earlier")
MAX_REFERENCES, MAX_SHARED, MAX_NEW = 3, 3, 2
LAYOUT_ITEMS = 30       # the memory is learned from the last 30 train items of every user
NEGATIVES = 19


def recency(gap: int) -> str:
    return "latest" if gap <= 1 else "recent" if gap <= 3 else "earlier"


class AttributeFeatures:
    def __init__(self, items: Dict[str, dict], kind: str):
        self.items, self.kind, self.aspects = items, kind, ASPECTS[kind]
        self.names = ([f"{a}:{r}" for a in self.aspects for r in RECENCY] + [f"{a}:new" for a in self.aspects]
                      + [f"{a}:several" for a in self.aspects] + ["no_link"])
        self.index = {n: i for i, n in enumerate(self.names)}
        self._cache: Dict[str, dict] = {}

    def _values(self, item_id: str) -> dict:
        if item_id not in self._cache:
            d = describe(self.items.get(item_id) or {}, self.kind)
            self._cache[item_id] = {a: values(d[a]) for a in self.aspects}
        return self._cache[item_id]

    def __call__(self, history: Sequence[str], item_id: str) -> np.ndarray:
        past, item, n = [self._values(h) for h in history], self._values(item_id), len(history) + 1
        shared, new = [], []
        for a in self.aspects:
            if not item[a]:
                continue
            refs = [k for k, p in enumerate(past, 1) if p[a] & item[a]]
            if refs:
                shared.append((a, refs[-MAX_REFERENCES:]))
            elif any(p[a] for p in past) or a == "item type":
                new.append(a)
        x = np.zeros(len(self.names))
        for a, refs in shared[:MAX_SHARED]:
            x[self.index[f"{a}:{recency(n - refs[-1])}"]] = 1
            x[self.index[f"{a}:several"]] = len(refs) >= 2
        for a in new[:MAX_NEW]:
            x[self.index[f"{a}:new"]] = 1
        x[self.index["no_link"]] = not shared
        return x


class EmbeddingFeatures:
    names = ["max_sim_last3", "max_sim_mid", "max_sim_old", "mean_sim", "max_sim", "centroid_sim", "same_series"]
    _FORMAT = re.compile(r"paperback|hardcover|edition|kindle|audio|unabridged|abridged|mass market|illustrated|"
                         r"boxed set|box set|board book|large print|picture ?book|book \d|cd|dvd|reprint|classic", re.I)
    _NUMBER = re.compile(r"[,:;]?\s*(book|volume|vol\.?|no\.?|number|part|#)\s*\d+\s*$|\s*\d+\s*$", re.I)

    def __init__(self, items: Dict[str, dict], embeddings: Dict[str, np.ndarray]):
        self.items, self.emb = items, embeddings
        self._series: Dict[str, set] = {}

    def series(self, item_id: str) -> set:
        """Series names given in brackets in the title, such as "(Nancy Drew, Book 12)"."""
        if item_id not in self._series:
            out = set()
            for g in re.findall(r"\(([^()]{3,80})\)", str((self.items.get(item_id) or {}).get("title") or "")):
                g = self._NUMBER.sub("", g.strip()).strip(" ,.-").lower()
                g = re.sub(r"\s+series$|^the\s+", "", g).strip()
                if len(g) >= 3 and not self._FORMAT.search(g):
                    out.add(g)
            self._series[item_id] = out
        return self._series[item_id]

    def __call__(self, history: Sequence[str], item_id: str) -> np.ndarray:
        e = self.emb.get(item_id)
        past = np.array([self.emb[h] for h in history if h in self.emb], dtype=np.float32)
        if e is None or len(past) == 0:
            return np.zeros(len(self.names))
        sim = past @ e
        best = lambda v: float(v.max()) if len(v) else 0.0
        centroid, own = past.mean(0), self.series(item_id)
        return np.array([best(sim[-3:]), best(sim[-10:-3]), best(sim[:-10]), float(sim.mean()), float(sim.max()),
                         float(centroid @ e / (np.linalg.norm(centroid) + 1e-9)),
                         float(bool(own) and any(own & self.series(h) for h in history))])


class _Stats:
    """Sums over positives (P) and negatives (N): count, sum and sum of squares."""

    def __init__(self, dim: int):
        self.n_pos = self.n_neg = 0.0
        self.pos, self.pos2, self.neg, self.neg2 = (np.zeros(dim) for _ in range(4))

    def add(self, pos: np.ndarray, neg: np.ndarray) -> None:
        self.n_pos += 1
        self.pos += pos
        self.pos2 += pos * pos
        self.n_neg += len(neg)
        self.neg += neg.sum(0)
        self.neg2 += (neg * neg).sum(0)


class RelationalMemory:
    def __init__(self, data: Dataset, features, gamma: float, seed: int = 42):
        self.features, self.gamma, self.history_size = features, gamma, data.cfg["history_size"]
        self.gaussian = isinstance(features, EmbeddingFeatures)
        dim = len(features.names)
        self.total, self.own = _Stats(dim), defaultdict(lambda: _Stats(dim))
        pool = sorted({x for n in data.negatives.values() for x in n["test_neg"] if x in data.items})
        rng, self.n_windows = random.Random(seed), 0
        for user in data.users:
            train = data.train(user)
            seen = set(train)
            for end in self._window_ends(train, data.cfg["window_size"]):
                negatives: List[str] = []
                while len(negatives) < NEGATIVES:
                    x = rng.choice(pool)
                    if x not in seen and x not in negatives:
                        negatives.append(x)
                history = train[max(0, end - self.history_size):end]
                pos = features(history, train[end])
                neg = np.array([features(history, x) for x in negatives])
                self.total.add(pos, neg)
                self.own[user].add(pos, neg)
                self.n_windows += 1

    @staticmethod
    def _window_ends(train: List[str], size: int) -> List[int]:
        """Windows of `size` items over the last 30 train items that still have a next train item."""
        recent = min(len(train), LAYOUT_ITEMS)
        offset = len(train) - recent
        return [offset + k for k in range(size, recent, size)]

    def featurize(self, history: Sequence[str], item_ids: Sequence[str]) -> np.ndarray:
        return np.array([self.features(history[-self.history_size:], x) for x in item_ids])

    def score(self, user: str, x: np.ndarray) -> np.ndarray:
        """Log-likelihood ratio (next item vs negative) of each row of x, without the user's own windows."""
        t, o, g = self.total, self.own.get(user) or _Stats(x.shape[1]), self.gamma
        n_pos, pos, n_neg, neg = t.n_pos - o.n_pos, t.pos - o.pos, t.n_neg - o.n_neg, t.neg - o.neg
        if self.gaussian:
            pos2, neg2 = t.pos2 - o.pos2, t.neg2 - o.neg2
            n, c = max(n_pos, 1), n_pos + g
            mu_p = (pos + g * (pos / n)) / c
            var_p = np.maximum((pos2 + g * (pos2 / n)) / c - mu_p ** 2, 1e-4)
            m = max(n_neg, 1)
            mu_n = neg / m
            var_n = np.maximum(neg2 / m - mu_n ** 2, 1e-4)
            loglik = lambda mu, var: -0.5 * (((x - mu) ** 2) / var + np.log(2 * np.pi * var)).sum(1)
            return loglik(mu_p, var_p) - loglik(mu_n, var_n)
        prior = (pos + 1) / (n_pos + 2)
        p = np.clip((pos + g * prior) / (n_pos + g), 1e-4, 1 - 1e-4)
        q = np.clip((neg + 1) / (n_neg + 2), 1e-4, 1 - 1e-4)
        return x @ np.log(p) + (1 - x) @ np.log(1 - p) - (x @ np.log(q) + (1 - x) @ np.log(1 - q))
