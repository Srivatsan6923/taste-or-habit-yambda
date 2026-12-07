"""Shared data structures; split.py fills them."""
from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

LISTEN_PLUS_THRESHOLD = 50.0  # Yambda paper: a listen counts as positive at >= 50% played
# An enum takes 1 byte per row; as strings the 48M-row event_type column costs ~0.7 GB.
EVENT_TYPE = pl.Enum(["listen", "like", "dislike", "unlike", "undislike"])


@dataclass
class Split:
    """One temporal split, in contiguous index space.

    train / train_listens_plus hold events strictly before `cutoff_ts`.
    targets hold the positives in [window_start, window_end) for users with train history.
    """
    n_users: int
    n_items: int
    user_index: dict[int, int]
    item_index: dict[int, int]
    train: pl.DataFrame               # u, i, ts, is_organic, event_type, played_ratio_pct
    train_listens_plus: pl.DataFrame  # u, i, ts, is_organic
    targets: pl.DataFrame             # u, i, target_type, is_organic, is_repeat, first_ts
    cutoff_ts: int
    window_start: int
    window_end: int
    mode: str = "test"
    meta: dict = field(default_factory=dict)

    def eval_users(self, target_type: str = "listen_plus") -> "pl.Series":
        """Users that have at least one target of this type (the evaluated population)."""
        return (self.targets.filter(pl.col("target_type") == target_type)
                .get_column("u").unique().sort())
