"""The two preference-based scores.

SemanticScore          does the candidate match the text of the user's latest preference?
CollaborativeMemory    what kind of item did users with a similar preference choose next?

Both are learned from the same examples: a window of a memory user, the next train item (positive) and
sampled negatives. Statistics of the target user are left out of the collaborative memory.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Sequence

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class Example:
    user: str
    window: int
    history: List[str]
    items: List[str]        # the next item, then the negatives


class Setting(NamedTuple):
    K: int                  # preference groups
    M: int                  # item content clusters
    alpha: float            # smoothing toward the pooled distribution
    soft: bool              # soft assignment to the top groups, or the nearest group only


def centred_similarity(preference: np.ndarray, items: np.ndarray) -> np.ndarray:
    """Cosine of the preference with each candidate, minus the mean over the candidates."""
    s = items @ preference
    return s - s.mean()


class SemanticScore:
    """log N(s; positives) - log N(s; negatives) of the centred preference-item similarity s."""

    def __init__(self, similarities: Sequence[np.ndarray]):
        pos = np.array([s[0] for s in similarities])
        neg = np.concatenate([s[1:] for s in similarities])
        self.pos, self.neg = (pos.mean(), pos.var()), (neg.mean(), neg.var())

    def __call__(self, similarity: np.ndarray) -> np.ndarray:
        loglik = lambda mean, var: -0.5 * (similarity - mean) ** 2 / var - 0.5 * np.log(var)
        return loglik(*self.pos) - loglik(*self.neg)


def cluster_items(embeddings: Dict[str, np.ndarray], M: int) -> Dict[str, int]:
    ids = sorted(embeddings)
    labels = KMeans(M, n_init=1, max_iter=100, random_state=0).fit(np.stack([embeddings[i] for i in ids])).labels_
    return dict(zip(ids, labels.tolist()))


class Groups:
    """K-means groups of preference embeddings."""

    def __init__(self, preferences: np.ndarray, K: int, tau: float, top: int):
        km = KMeans(K, n_init=4, random_state=0).fit(preferences)
        self.K, self.labels, self.tau, self.top = K, km.labels_, tau, top
        self.centres = np.stack([c / max(np.linalg.norm(c), 1e-9) for c in km.cluster_centers_])

    def assign(self, preference: np.ndarray, soft: bool) -> np.ndarray:
        s, w = self.centres @ preference, np.zeros(self.K)
        if not soft:
            w[int(np.argmax(s))] = 1
            return w
        best = np.argsort(-s)[:self.top]
        e = np.exp((s[best] - s[best].max()) / self.tau)
        w[best] = e / e.sum()
        return w


class PooledGroups:
    """Ablation: every window in one group."""

    def __init__(self, preferences: np.ndarray):
        self.K, self.labels = 1, np.zeros(len(preferences), int)

    def assign(self, preference: np.ndarray, soft: bool) -> np.ndarray:
        return np.ones(1)


class RandomGroups:
    """Ablation: the group sizes of `groups`, with windows and users assigned at random."""

    def __init__(self, groups: Groups, seed: int = 0):
        self.K, self.rng = groups.K, np.random.default_rng(100 + seed)
        self.share = np.bincount(groups.labels, minlength=self.K) / len(groups.labels)
        self.labels = self.rng.permutation(groups.labels)

    def assign(self, preference: np.ndarray, soft: bool) -> np.ndarray:
        return np.eye(self.K)[self.rng.choice(self.K, p=self.share)]


class CollaborativeMemory:
    """For every preference group: how often the next item (and the negatives) fall in each item cluster."""

    def __init__(self, examples: Sequence[Example], groups, item_cluster: Dict[str, int], setting: Setting):
        self.groups, self.cluster, self.setting = groups, item_cluster, setting
        shape = (groups.K, setting.M)
        self.pos, self.neg = np.zeros(shape), np.zeros(shape)
        self.own_pos, self.own_neg = defaultdict(lambda: np.zeros(shape)), defaultdict(lambda: np.zeros(shape))
        for example, g in zip(examples, groups.labels):
            first, *rest = self._clusters(example.items)
            self.pos[g, first] += 1
            self.own_pos[example.user][g, first] += 1
            for m in rest:
                self.neg[g, m] += 1
                self.own_neg[example.user][g, m] += 1

    def _clusters(self, item_ids: Sequence[str]) -> List[int]:
        return [self.cluster.get(x, 0) for x in item_ids]

    def _smoothed(self, counts: np.ndarray) -> np.ndarray:
        pooled = (counts.sum(0) + 1) / (counts.sum() + self.setting.M)
        alpha = self.setting.alpha
        return (counts + alpha * pooled) / (counts.sum(1, keepdims=True) + alpha)

    def score(self, user: str, preference: np.ndarray, item_ids: Sequence[str]) -> np.ndarray:
        w, m = self.groups.assign(preference, self.setting.soft), np.array(self._clusters(item_ids))
        pos = self.pos - self.own_pos[user] if user in self.own_pos else self.pos
        neg = self.neg - self.own_neg[user] if user in self.own_neg else self.neg
        return np.log(w @ self._smoothed(pos)[:, m] + 1e-12) - np.log(w @ self._smoothed(neg)[:, m] + 1e-12)
