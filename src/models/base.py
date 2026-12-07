"""Recommender interface shared by every model, and the train_filter / state_filter
split between what a model learns from and what it sees at recommend time."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import polars as pl

from src.data.types import Split


STATE_COLS = ["u", "i", "ts", "is_organic"]


def filter_train(split: Split, train_filter: str = "all", seed: int = 0) -> pl.DataFrame:
    """Listen+ training interactions for one training-data condition.

    "all"            every Listen+ event (the paper's setting)
    "organic"        only events the user found themselves
    "recommended"    only events driven by the incumbent recommender
    "random_matched" a seeded uniform subsample of ALL Listen+ events with exactly as many
                     rows as "organic": the sample-size control, so organic minus
                     random_matched isolates event source from data quantity
    "weighted:<w>"   all events, with a `weight` column: 1 for organic, w for recommended
    Every condition returns a `weight` column (1.0 unless weighted). Rows keep (u, ts) order.
    """
    lp = split.train_listens_plus
    if train_filter == "all":
        return lp.with_columns(pl.lit(1.0).alias("weight"))
    if train_filter == "organic":
        return lp.filter(pl.col("is_organic")).with_columns(pl.lit(1.0).alias("weight"))
    if train_filter == "recommended":
        return lp.filter(~pl.col("is_organic")).with_columns(pl.lit(1.0).alias("weight"))
    if train_filter == "random_matched":
        n = int(lp.get_column("is_organic").sum())
        rows = np.sort(np.random.default_rng(seed).choice(lp.height, n, replace=False))
        return lp[rows].with_columns(pl.lit(1.0).alias("weight"))
    if train_filter.startswith("weighted:"):
        w = float(train_filter.split(":", 1)[1])
        return lp.with_columns(
            pl.when(pl.col("is_organic")).then(1.0).otherwise(w).alias("weight"))
    raise ValueError(f"unknown train_filter {train_filter!r}")


def user_state(split: Split, state_filter: str = "all", seed: int = 0) -> pl.DataFrame:
    """Listen+ events (u, i, ts, is_organic) a model conditions on at recommend time.

    Why separate from filter_train: a model trained on organic events must still see the
    user's full history when it recommends; deleting rec-driven plays from the profile
    confounds "what the model learned" with "what it was allowed to look at".
    "all" (default) = every train Listen+ event, whatever the training condition. The other
    values are filter_train's, for the state ablation; weights are dropped (state is what
    the user did, not a training knob).
    """
    return filter_train(split, state_filter, seed).select(STATE_COLS)


def check_cfg(model: str, cfg: dict, allowed: list[str]) -> None:
    """Raise on fit() keys the model does not know (typos must not run silently).

    The message matches Python's own, so registry.call_with_supported can still drop the
    runner keys (seed, num_threads, data_root, val_split) a model does not use.
    """
    if cfg:
        key = next(iter(cfg))
        raise TypeError(f"{model}.fit() got an unexpected keyword argument '{key}'; "
                        f"allowed: {sorted(allowed)}")


def topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
    """Row-wise top-k item indices, best first. argpartition keeps this O(n_items)."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


class Recommender(ABC):
    """fit() learns from a Split's train side; recommend() ranks the full catalog.

    User state is frozen at the split cutoff, matching the Yambda protocol (daily offline
    updates). Seen items are NOT excluded by default: re-listening is most of music.
    """
    name: str = "base"

    @abstractmethod
    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            **cfg) -> "Recommender":
        """Learn parameters from filter_train(split, train_filter); build the per-user
        history used at recommend time from user_state(split, state_filter)."""
        ...

    @abstractmethod
    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        """Return an int array [len(users), k] of item indices, best first."""
        ...
