"""ItemKNN: item-to-item collaborative filtering with cosine similarity (course: item-item
similarity, "people who played i also played j"; Linden et al. 2003 at Amazon).

    sim(i, j) = <x_i, x_j> / (|x_i| |x_j|),  x_i = column i of the user x item Listen+ matrix
    score(u, j) = sum_i p_ui * sim(i, j),     p_ui = recency-decayed play count of i by u

Only the top-N neighbours of each item are kept, so the similarity matrix is n_items x N
sparse instead of n_items^2 dense.

Complexity (U users, I items, |I_u| distinct items of user u, N neighbours):
  similarity: sum_u |I_u|^2 multiply-adds (each user contributes every pair of their items),
              done in item blocks whose output nonzeros are bounded by `block_budget`, so
              peak memory is O(block_budget) regardless of I.
  storage:    I * N entries (8 bytes each: int32 index + float32 value).
  scoring:    sum_u |I_u| * N per user batch, again chunked by an output-nonzero budget.
"""
from __future__ import annotations

import copy

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.data.types import Split
from src.models.base import Recommender, check_cfg, filter_train, user_state
from src.models.pop import (DecayPop, chunks_by_cost, decayed_weights, ranking, sparse_topk,
                            user_item_matrix)


def column_normalize(X: sp.csr_matrix) -> sp.csr_matrix:
    """Scale each item column to unit L2 norm, so X^T X holds cosines. Empty columns stay 0."""
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
    inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
    return (X @ sp.diags(inv.astype(np.float32))).tocsr()


def keep_top_n(block: sp.csr_matrix, n: int, items: np.ndarray, keep_self: bool) -> sp.csr_matrix:
    """Keep the n largest entries per row of a similarity block.

    argpartition per row is O(row nnz); a global sort of the block would be O(nnz log nnz)
    and was 20x slower in profiling. keep_self=False drops sim(i, i) = 1, which otherwise
    lets a user's own history re-score itself (good for re-listening, bad for discovery).
    """
    ptr, idx = block.indptr, block.indices
    rows = np.repeat(np.arange(block.shape[0]), np.diff(ptr))
    val = block.data.copy()
    if not keep_self:
        val[idx == items[rows]] = -np.inf
    keep = np.zeros(len(val), dtype=bool)
    for r in range(block.shape[0]):
        s, e = ptr[r], ptr[r + 1]
        if e - s <= n:
            keep[s:e] = True
        else:
            keep[s + np.argpartition(-val[s:e], n - 1)[:n]] = True
    keep &= np.isfinite(val)
    return sp.csr_matrix((val[keep], (rows[keep], idx[keep])), shape=block.shape)


def cosine_top_n(X: sp.csr_matrix, n: int, keep_self: bool = True,
                 block_budget: float = 1e7) -> sp.csr_matrix:
    """Item x item top-n cosine similarity, computed one block of items at a time.

    Block cost for item i = sum over its users of |I_u| (an upper bound on the nonzeros of
    row i of X^T X), capped at n_items. Blocks are cut so their summed cost <= block_budget.
    """
    Xn = column_normalize(X.astype(np.float32))
    XnT = Xn.T.tocsr()                                   # items x users
    user_len = np.diff(Xn.indptr).astype(np.float64)
    cost = np.minimum((XnT != 0).astype(np.float64) @ user_len, X.shape[1])
    blocks = []
    for items in chunks_by_cost(cost, block_budget):
        blocks.append(keep_top_n((XnT[items] @ Xn).tocsr(), n, items, keep_self))
    return sp.vstack(blocks, format="csr")


def recent_items_only(lp: pl.DataFrame, max_user_items: int | None) -> pl.DataFrame:
    """Events of each user's `max_user_items` most recently played distinct items.

    Why: similarity cost grows with sum_u |I_u|^2, so a handful of users with 20K-item
    histories can dominate it. Capping them (only for the similarity, not the profiles)
    bounds the cost at n_users * max_user_items^2, the usual production safeguard.
    """
    if max_user_items is None:
        return lp
    last = lp.group_by("u", "i").agg(pl.col("ts").max())
    keep = last.filter(pl.col("ts").rank("ordinal", descending=True).over("u") <= max_user_items)
    return lp.join(keep.select("u", "i"), on=["u", "i"], how="semi")


class ItemKNN(Recommender):
    """Item-to-item cosine kNN over Listen+ with recency-weighted user profiles.

    The similarity matrix uses log1p(weighted play count): damping keeps one obsessive
    re-listener from dominating an item's vector. Users whose scores cover fewer than k
    items are filled with DecayPop.
    """
    name = "itemknn"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            n_neighbors: int = 100, half_life_hours: float = 72.0,
            pop_half_life_hours: float = 24.0, keep_self: bool = True,
            max_user_items: int | None = None, block_budget: float = 1e7, seed: int = 0,
            **cfg) -> "ItemKNN":
        """Similarity and fallback learn from filter_train(train_filter); the profiles that
        get multiplied by the similarity come from user_state(state_filter)."""
        check_cfg(self.name, cfg, ["n_neighbors", "half_life_hours", "pop_half_life_hours",
                                   "keep_self", "max_user_items", "block_budget", "seed"])
        lp = filter_train(split, train_filter, seed)
        lp_sim = recent_items_only(lp, max_user_items)
        counts = user_item_matrix(lp_sim, lp_sim.get_column("weight").to_numpy(), split)
        counts.data = np.log1p(counts.data)
        self.sim_ = cosine_top_n(counts, n_neighbors, keep_self, block_budget)
        self.n_neighbors, self.block_budget = n_neighbors, block_budget
        self.train_size_ = lp.height
        return self.set_state(split, train_filter, state_filter, half_life_hours,
                              pop_half_life_hours, seed)

    def set_state(self, split: Split, train_filter: str, state_filter: str,
                  half_life_hours: float, pop_half_life_hours: float,
                  seed: int = 0) -> "ItemKNN":
        """Recency-decayed profiles from user_state, DecayPop fallback from train_filter.
        Cheap next to the similarity, so tuning re-runs only this per trial."""
        state = user_state(split, state_filter, seed).with_columns(pl.lit(1.0).alias("weight"))
        self.profile_ = user_item_matrix(
            state, decayed_weights(state, half_life_hours, per_user=True), split)
        self.pop_ = DecayPop().fit(split, train_filter, half_life_hours=pop_half_life_hours,
                                   seed=seed)
        return self

    def with_neighbors(self, n_neighbors: int, keep_self: bool) -> "ItemKNN":
        """Copy whose similarity keeps only the top n_neighbors per item.

        Exact when this model was fit with keep_self=True and n_neighbors > the new n: the
        top-n without sim(i, i) lies inside the top-(n+1) with it. Lets tune() pay for the
        sum_u |I_u|^2 similarity product once instead of once per trial.
        """
        out = copy.copy(self)
        items = np.arange(self.sim_.shape[0])
        out.sim_ = keep_top_n(self.sim_, n_neighbors, items, keep_self)
        out.n_neighbors = n_neighbors
        return out

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        """Score users in chunks so the sparse product P_chunk @ S stays under the budget."""
        P = self.profile_[np.asarray(users)]
        fallback = ranking(self.pop_.scores_, k)
        cost = np.minimum(np.diff(P.indptr) * self.n_neighbors, split.n_items)
        out = [sparse_topk((P[rows] @ self.sim_).tocsr(), k, fallback)
               for rows in chunks_by_cost(cost, self.block_budget)]
        return np.vstack(out) if out else np.empty((0, k), dtype=np.int64)
