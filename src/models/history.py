"""UserHistory: recommend what the user already plays, most recent and most frequent first.

Why this baseline: music is dominated by re-listening (a third or more of next-day Listen+
targets are repeats), and the Yambda paper does not exclude seen items. A model that only
replays history tells us how much of a learned model's NDCG is habit rather than taste.
The paper does not report it.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.data.types import Split
from src.models.base import Recommender, check_cfg, filter_train, user_state
from src.models.pop import DecayPop, decayed_weights, ranking, sparse_topk, user_item_matrix


class UserHistory(Recommender):
    """score(u, i) = sum over u's train Listen+ plays of i of w * 0.5^(age / h).

    Items outside the history are ranked by DecayPop (its own half-life), so every user
    gets k items. Cost: O(nnz) to fit, O(|I_u| + k) per user to recommend; no dense rows.
    """
    name = "history"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            half_life_hours: float = 72.0, pop_half_life_hours: float = 24.0, seed: int = 0,
            **cfg) -> "UserHistory":
        """The history comes from user_state (default: all Listen+); train_filter only
        changes the DecayPop fallback, the one learned part of this model."""
        check_cfg(self.name, cfg, ["half_life_hours", "pop_half_life_hours", "seed"])
        state = user_state(split, state_filter, seed).with_columns(pl.lit(1.0).alias("weight"))
        values = decayed_weights(state, half_life_hours, per_user=True)
        self.history_ = user_item_matrix(state, values, split)
        self.pop_ = DecayPop().fit(split, train_filter, half_life_hours=pop_half_life_hours,
                                   seed=seed)
        self.train_size_ = filter_train(split, train_filter, seed).height
        return self

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        return sparse_topk(self.history_[np.asarray(users)], k, ranking(self.pop_.scores_, k))
