"""Load Yambda flat files into the canonical events frame and an embedding matrix.

Memory matters: Yambda-50M has ~48M events, so we scan lazily, select only the needed
columns, cast to the final dtypes before collecting, and never touch pandas here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.data.split import is_sorted_by
from src.data.types import EVENT_TYPE

DAY = 86_400
EVENT_COLUMNS = ("uid", "item_id", "timestamp", "is_organic", "event_type",
                 "played_ratio_pct", "track_length_seconds")


def _resolve(root: str | Path, name: str) -> Path:
    """Accept either the dataset directory or the parquet file itself."""
    p = Path(root)
    return p if p.suffix == ".parquet" else p / name


def infer_ts_multiplier(ts_min: int, ts_max: int,
                        expected_span_days: tuple[float, float] = (200, 400)) -> int:
    """Seconds per raw timestamp unit (1 or 5), chosen so the span looks like the dataset's.

    Yambda's docs do not state the unit. The real data spans ~300 days, so we test which
    unit puts the span inside `expected_span_days` and fail loudly if neither does.
    """
    lo, hi = expected_span_days
    span = ts_max - ts_min
    for mult in (1, 5):
        if lo <= span * mult / DAY <= hi:
            return mult
    raise ValueError(
        f"timestamp span {span} raw units is {span / DAY:.1f} days as seconds or "
        f"{span * 5 / DAY:.1f} days as 5-second units; neither is in {expected_span_days}. "
        "Pass expected_span_days to override.")


def load_events(root: str | Path,
                expected_span_days: tuple[float, float] = (200, 400)) -> pl.DataFrame:
    """Canonical events frame: uid, item_id, ts (seconds), is_organic (bool), event_type,
    played_ratio_pct, track_length_seconds; sorted by (uid, ts)."""
    lf = pl.scan_parquet(_resolve(root, "multi_event.parquet")).select(EVENT_COLUMNS)
    bounds = lf.select(pl.col("timestamp").min().alias("lo"),
                       pl.col("timestamp").max().alias("hi")).collect()
    mult = infer_ts_multiplier(int(bounds["lo"][0]), int(bounds["hi"][0]), expected_span_days)
    events = lf.select(
        pl.col("uid").cast(pl.Int64),
        pl.col("item_id").cast(pl.Int64),
        (pl.col("timestamp").cast(pl.Int64) * mult).alias("ts"),
        pl.col("is_organic").cast(pl.Boolean),
        pl.col("event_type").cast(pl.String).cast(EVENT_TYPE),
        pl.col("played_ratio_pct").cast(pl.Float32),
        pl.col("track_length_seconds").cast(pl.Float32),
    ).collect()
    # Sorting 48M rows costs ~4x the frame in RAM; the Yambda files are usually already
    # in (uid, timestamp) order, so check first (one cheap pass) and sort only if needed.
    if not is_sorted_by(events, "uid", "ts"):
        events = events.sort("uid", "ts")
    return events


def load_embeddings(root: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(raw_item_ids [n], normalized_embed float32 [n, d], d), sorted by raw item id.

    Only `normalized_embed` is read: cosine-style models need unit vectors, and skipping
    the raw `embed` column halves the read.
    """
    df = (pl.scan_parquet(_resolve(root, "embeddings.parquet"))
          .select("item_id", "normalized_embed").sort("item_id").collect())
    d = int(df["normalized_embed"].list.len().max())
    matrix = (df["normalized_embed"].cast(pl.List(pl.Float32)).list.to_array(d)
              .to_numpy().astype(np.float32, copy=False))
    return df["item_id"].to_numpy(), matrix, d


def align_embeddings(item_index: dict[int, int], raw_ids: np.ndarray,
                     matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Embedding matrix in a Split's item index space: ([n_items, d], has_embedding mask).

    Items without an embedding get a zero row so downstream code can index by item idx
    directly and use the mask to fall back (e.g. to a learned ID embedding).
    """
    out = np.zeros((len(item_index), matrix.shape[1]), dtype=np.float32)
    has = np.zeros(len(item_index), dtype=bool)
    idx = np.fromiter((item_index.get(int(r), -1) for r in raw_ids), np.int64, len(raw_ids))
    keep = idx >= 0
    out[idx[keep]] = matrix[keep]
    has[idx[keep]] = True
    return out, has
