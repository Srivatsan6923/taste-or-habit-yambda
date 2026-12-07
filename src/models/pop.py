"""Non-personalized baselines (Random, MostPop, DecayPop) plus helpers the other classical
models share (decayed interaction matrices, sparse top-k with a popularity fallback).

Every model here trains on `filter_train(split, train_filter)`: Listen+ events with a
`weight` column (1, or w for recommended events under "weighted:<w>"). The popularity
models have no per-user state, so `state_filter` is accepted for a uniform API and ignored.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.data.types import Split
from src.models.base import Recommender, check_cfg, filter_train, topk_from_scores

HOUR = 3600


# ---------------------------------------------------------------- shared helpers

def decayed_weights(lp: pl.DataFrame, half_life_hours: float | None,
                    per_user: bool = False, cutoff_ts: int | None = None) -> np.ndarray:
    """weight * 0.5 ** (age / half_life) for each event (float64).

    Global scores (DecayPop) measure age from the split cutoff. Per-user scores measure age
    from the user's own last train event: a per-user constant factor never changes that
    user's ranking, and it stops inactive users' histories from underflowing to 0.
    half_life_hours=None means no decay (plain weighted counts).
    """
    w = lp.get_column("weight").to_numpy().astype(np.float64)
    if half_life_hours is None:
        return w
    if per_user:
        ref = lp.select(pl.col("ts").max().over("u")).to_series().to_numpy()
    else:
        ref = np.full(lp.height, cutoff_ts)
    age_h = (ref - lp.get_column("ts").to_numpy()) / HOUR
    return w * np.exp2(-age_h / half_life_hours)


def user_item_matrix(lp: pl.DataFrame, values: np.ndarray, split: Split) -> sp.csr_matrix:
    """CSR [n_users, n_items]; repeated (u, i) events are summed (a play count)."""
    m = sp.csr_matrix((values, (lp.get_column("u").to_numpy(), lp.get_column("i").to_numpy())),
                      shape=(split.n_users, split.n_items))
    m.sum_duplicates()
    return m


def item_scores(lp: pl.DataFrame, values: np.ndarray, n_items: int) -> np.ndarray:
    """Per-item sum of event values: the popularity vector behind MostPop and DecayPop."""
    return np.bincount(lp.get_column("i").to_numpy(), weights=values, minlength=n_items)


def ranking(scores: np.ndarray, k: int) -> np.ndarray:
    """Top-k item indices of one global score vector, best first."""
    return topk_from_scores(scores[None, :], k)[0].astype(np.int64)


def row_topk(items: np.ndarray, scores: np.ndarray, k: int, fallback: np.ndarray) -> np.ndarray:
    """Top-k of one sparse row; slots the row cannot fill come from `fallback` (best first).

    Why: personalized scores (history, ItemKNN) cover only a few thousand items, but the
    evaluator wants exactly k items per user. A popularity fallback is what a production
    candidate generator does for thin users.
    """
    if len(items) > k:
        part = np.argpartition(-scores, k - 1)[:k]
        items, scores = items[part], scores[part]
    top = items[np.argsort(-scores, kind="stable")]
    if len(top) == k:
        return top
    extra = fallback[~np.isin(fallback, top)][: k - len(top)]
    return np.concatenate([top, extra])


def sparse_topk(scores: sp.csr_matrix, k: int, fallback: np.ndarray) -> np.ndarray:
    """row_topk for every row of a CSR score matrix -> int64 [n_rows, k].

    `fallback` needs k items: at most len(row) of them overlap the row, and the row then
    needs only k - len(row) extra.
    """
    out = np.empty((scores.shape[0], k), dtype=np.int64)
    ptr, idx, val = scores.indptr, scores.indices, scores.data
    for r in range(scores.shape[0]):
        s, e = ptr[r], ptr[r + 1]
        out[r] = row_topk(idx[s:e], val[s:e], k, fallback)
    return out


def chunks_by_cost(costs: np.ndarray, budget: float):
    """Yield contiguous index ranges whose summed cost stays under `budget` (>= 1 item each).

    Used to cap peak memory of sparse products: cost = upper bound on output nonzeros.
    """
    start, acc = 0, 0.0
    for j, c in enumerate(costs):
        if j > start and acc + c > budget:
            yield np.arange(start, j)
            start, acc = j, 0.0
        acc += c
    if start < len(costs):
        yield np.arange(start, len(costs))


# ---------------------------------------------------------------- models

class Random(Recommender):
    """Uniform random ranking over the full catalog: the floor every model must beat.

    The generator is seeded from (seed, first user of the call): the runner calls
    recommend() once per user chunk, and a per-call reseed from `seed` alone would hand
    every chunk the same lists. Same users in, same lists out.
    """
    name = "random"
    supports_weights = False  # ignores weights; a weighted run would duplicate "all"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            seed: int = 0, **cfg) -> "Random":
        check_cfg(self.name, cfg, ["seed"])
        self.seed = seed
        self.train_size_ = filter_train(split, train_filter, seed).height
        return self

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        first = int(users[0]) if len(users) else 0
        rng = np.random.default_rng([self.seed, first])
        out = np.empty((len(users), k), dtype=np.int64)
        for r in range(len(users)):
            out[r] = rng.choice(split.n_items, k, replace=False)
        return out


class DecayPop(Recommender):
    """Global popularity with exponential time decay: score_i = sum_e w_e 0.5^(age_e / h).

    Why decay: the test day's hits are this week's hits. h=None gives plain MostPop.
    The same list goes to every user, so recommend() is a broadcast, not a scoring pass.
    `seed` only matters for train_filter="random_matched".
    """
    name = "decaypop"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            half_life_hours: float | None = 24.0, seed: int = 0, **cfg) -> "DecayPop":
        check_cfg(self.name, cfg, ["half_life_hours", "seed"])
        lp = filter_train(split, train_filter, seed)
        values = decayed_weights(lp, half_life_hours, cutoff_ts=split.cutoff_ts)
        self.scores_ = item_scores(lp, values, split.n_items)
        self.train_size_ = lp.height
        return self

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        return np.tile(ranking(self.scores_, k), (len(users), 1))


class MostPop(DecayPop):
    """Most Listen+ events in train (weighted counts): the paper's MostPop."""
    name = "mostpop"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            seed: int = 0, **cfg) -> "MostPop":
        check_cfg(self.name, cfg, ["seed"])
        return super().fit(split, train_filter, half_life_hours=None, seed=seed)
