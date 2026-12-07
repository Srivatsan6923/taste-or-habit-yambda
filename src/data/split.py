"""Yambda's modified Global Temporal Split (arXiv 2505.22238, Sec. 5).

Timeline for mode="test" (test_days=1, gap=30 min):

    |---------------- train ----------------|-gap-|------ test window (1 day) ------|
                                          cutoff  window_start                 window_end

mode="val" applies the same cut to the test split's training part: its last day becomes the
validation window, with its own gap, and training stops before that gap. User state is frozen
at the cutoff: models only see `train`; targets are what happens in the window.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.data.types import EVENT_TYPE, LISTEN_PLUS_THRESHOLD, Split

DAY = 86_400
TRAIN_COLS = ["u", "i", "ts", "is_organic", "event_type", "played_ratio_pct"]


def _window(ts_max: int, test_days: int, gap: int, mode: str) -> tuple[int, int, int]:
    """(cutoff, window_start, window_end). The test window is the last test_days*24h."""
    end = ts_max + 1
    start = end - test_days * DAY
    if mode == "val":
        end = start - gap          # validation ends where test-mode training ends
        start = end - DAY
    elif mode != "test":
        raise ValueError(f"mode must be 'test' or 'val', got {mode!r}")
    return start - gap, start, end


def _sorted_ids(*cols: pl.Series) -> pl.Series:
    """Sorted unique raw ids. Sorting makes the index identical across the test and val
    splits of the same data, and lets search_sorted encode without a hash join."""
    return pl.concat([c.cast(pl.Int64).unique() for c in cols]).unique().sort()


def is_sorted_by(df: pl.DataFrame, outer: str, inner: str) -> bool:
    """True if df is sorted by (outer, inner). Much cheaper than sorting 48M rows."""
    d_out, d_in = df[outer].diff(), df[inner].diff()
    return bool(((d_out > 0) | ((d_out == 0) & (d_in >= 0))).all())


def _encode(events: pl.DataFrame, users: pl.Series, items: pl.Series,
            keep: pl.Expr) -> pl.DataFrame:
    """Rows matching `keep`, raw ids replaced by contiguous indices, in TRAIN_COLS layout.
    Filtering first and encoding with search_sorted keeps peak memory near one copy."""
    part = events.lazy().filter(keep).select(
        "uid", "item_id", *TRAIN_COLS[2:]).collect()
    u = users.search_sorted(part["uid"]).cast(pl.Int32).alias("u")
    i = items.search_sorted(part["item_id"]).cast(pl.Int32).alias("i")
    return part.drop("uid", "item_id").insert_column(0, i).insert_column(0, u)


def is_positive() -> pl.Expr:
    """Yambda positives: Listen+ (played >= 50%) or Like."""
    return (((pl.col("event_type") == "listen")
             & (pl.col("played_ratio_pct") >= LISTEN_PLUS_THRESHOLD))
            | (pl.col("event_type") == "like"))


def build_targets(window: pl.DataFrame, train: pl.DataFrame) -> pl.DataFrame:
    """One row per (u, i, target_type) positive in the window, for warm users only.

    n_events counts the qualifying window events behind each row. The official Yambda
    evaluator keeps every test Listen+ event, so a track looped five times that day counts as
    five relevant items in IDCG and the Recall denominator; evaluate(multiplicity=True) uses
    n_events to reproduce that, while the default scores distinct items.
    is_organic follows the FIRST qualifying event: that event is the moment of discovery,
    so it decides whether the user found the track or the recommender served it.
    is_repeat checks train history of any event type, since a skip or a dislike still
    means the user has met the track.
    """
    warm = train.select(pl.col("u").unique())
    pos = window.filter(is_positive()).join(warm, on="u", how="semi")
    # Semi-join train against the (small) candidate pairs instead of taking unique (u, i)
    # over all of train: on Yambda-50M that unique alone would build a ~47M-row hash table.
    seen = (train.select("u", "i").join(pos.select("u", "i").unique(), on=["u", "i"],
                                        how="semi")
            .unique().with_columns(pl.lit(True).alias("is_repeat")))
    return (pos
            .with_columns(pl.when(pl.col("event_type") == "like").then(pl.lit("like"))
                          .otherwise(pl.lit("listen_plus")).alias("target_type"))
            .sort("ts", maintain_order=True)
            .group_by("u", "i", "target_type", maintain_order=True)
            .agg(pl.col("is_organic").first(), pl.col("ts").first().alias("first_ts"),
                 pl.len().cast(pl.Int32).alias("n_events"),
                 pl.col("is_organic").any().alias("_any_organic"))
            .join(seen, on=["u", "i"], how="left")
            .with_columns(pl.col("is_repeat").fill_null(False))
            .select("u", "i", "target_type", "is_organic", "is_repeat", "first_ts",
                    "n_events", "_any_organic")
            .sort("u", "target_type", "first_ts"))


def global_temporal_split(events: pl.DataFrame, embedding_item_ids: np.ndarray | None = None,
                          test_days: int = 1, gap_minutes: int = 30,
                          mode: str = "test") -> Split:
    """Split a canonical events frame (from load_events) into train, targets and eval users."""
    gap = gap_minutes * 60
    cutoff, w_start, w_end = _window(int(events["ts"].max()), test_days, gap, mode)
    users = _sorted_ids(events["uid"])
    extra = [pl.Series(np.asarray(embedding_item_ids))] if embedding_item_ids is not None else []
    items = _sorted_ids(events["item_id"], *extra)
    train = _encode(events, users, items, pl.col("ts") < cutoff)
    if not is_sorted_by(train, "u", "ts"):   # load_events output is already (uid, ts) sorted
        train = train.sort("u", "ts")
    window = _encode(events, users, items, (pl.col("ts") >= w_start) & (pl.col("ts") < w_end))
    targets = build_targets(window, train)
    lp = (train.filter((pl.col("event_type") == "listen")
                       & (pl.col("played_ratio_pct") >= LISTEN_PLUS_THRESHOLD))
          .select("u", "i", "ts", "is_organic"))
    meta = {
        "user_raw_ids": users.to_numpy(), "item_raw_ids": items.to_numpy(),
        "test_days": test_days, "gap_minutes": gap_minutes,
        "n_window_users": window["u"].n_unique(),
        "n_cold_users_dropped": window.join(train.select("u").unique(), on="u",
                                            how="anti")["u"].n_unique(),
        "n_targets_first_vs_any_organic_differ": int(
            (targets["is_organic"] != targets["_any_organic"]).sum()),
    }
    return Split(
        n_users=users.len(), n_items=items.len(),
        user_index=dict(zip(users.to_list(), range(users.len()))),
        item_index=dict(zip(items.to_list(), range(items.len()))),
        train=train, train_listens_plus=lp, targets=targets.drop("_any_organic"),
        cutoff_ts=cutoff, window_start=w_start, window_end=w_end, mode=mode, meta=meta)


def describe_split(split: Split) -> dict:
    """Headline numbers for a split: sizes, window bounds, target composition."""
    t = split.targets
    lp = t.filter(pl.col("target_type") == "listen_plus")
    train_items = split.train.select("i").unique()
    cold_items = lp.select("i").unique().join(train_items, on="i", how="anti").height
    share = lambda df, col: float(df[col].mean()) if df.height else float("nan")  # noqa: E731
    # Splits cached before n_events existed have no event counts: report NaN, not a guess.
    n_events = int(lp["n_events"].sum()) if "n_events" in lp.columns else float("nan")
    return {
        "mode": split.mode, "n_users": split.n_users, "n_items": split.n_items,
        "cutoff_ts": split.cutoff_ts, "window_start": split.window_start,
        "window_end": split.window_end,
        "train_days": (split.cutoff_ts - int(split.train["ts"].min())) / DAY,
        "n_train_events": split.train.height,
        "n_train_listens_plus": split.train_listens_plus.height,
        "train_listens_plus_organic_share": share(split.train_listens_plus, "is_organic"),
        "n_targets_listen_plus": lp.height,
        "n_targets_like": t.height - lp.height,
        "n_eval_users_listen_plus": lp["u"].n_unique(),
        "n_cold_users_dropped": split.meta.get("n_cold_users_dropped"),
        "target_organic_share": share(lp, "is_organic"),
        "target_repeat_share": share(lp, "is_repeat"),
        "target_items_cold_share": cold_items / max(lp["i"].n_unique(), 1),
        "mean_targets_per_eval_user": lp.height / max(lp["u"].n_unique(), 1),
        # events / pairs > 1 means within-day replays; the official metrics count each one.
        "n_window_listen_plus_events": n_events,
        "window_listen_plus_events_per_pair": n_events / max(lp.height, 1),
    }


def save_split(split: Split, out_dir: str | Path) -> None:
    """Cache a split: frames as parquet, id arrays as parquet, scalars as json.
    On Yambda-50M rebuilding the split costs minutes; loading this costs seconds."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split.train.write_parquet(out / "train.parquet")
    split.train_listens_plus.write_parquet(out / "train_listens_plus.parquet")
    split.targets.write_parquet(out / "targets.parquet")
    pl.DataFrame({"uid": split.meta["user_raw_ids"]}).write_parquet(out / "users.parquet")
    pl.DataFrame({"item_id": split.meta["item_raw_ids"]}).write_parquet(out / "items.parquet")
    scalars = {k: v for k, v in split.meta.items() if k not in ("user_raw_ids", "item_raw_ids")}
    (out / "split.json").write_text(json.dumps({
        "n_users": split.n_users, "n_items": split.n_items, "cutoff_ts": split.cutoff_ts,
        "window_start": split.window_start, "window_end": split.window_end,
        "mode": split.mode, "meta": scalars}, indent=2))


def load_split(out_dir: str | Path) -> Split:
    """Inverse of save_split."""
    out = Path(out_dir)
    info = json.loads((out / "split.json").read_text())
    users = pl.read_parquet(out / "users.parquet")["uid"].to_numpy()
    items = pl.read_parquet(out / "items.parquet")["item_id"].to_numpy()
    meta = {**info["meta"], "user_raw_ids": users, "item_raw_ids": items}
    return Split(
        n_users=info["n_users"], n_items=info["n_items"],
        user_index=dict(zip(users.tolist(), range(len(users)))),
        item_index=dict(zip(items.tolist(), range(len(items)))),
        train=pl.read_parquet(out / "train.parquet").with_columns(
            pl.col("event_type").cast(pl.String).cast(EVENT_TYPE)),
        train_listens_plus=pl.read_parquet(out / "train_listens_plus.parquet"),
        targets=pl.read_parquet(out / "targets.parquet"),
        cutoff_ts=info["cutoff_ts"], window_start=info["window_start"],
        window_end=info["window_end"], mode=info["mode"], meta=meta)


def main() -> None:
    """Build and cache the test and val splits once; later runs call load_split."""
    import argparse

    from src.data.load import load_embeddings, load_events

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--root", default="data/raw/50m")
    ap.add_argument("--out", default="data/splits/50m")
    ap.add_argument("--span", type=float, nargs=2, default=(200, 400),
                    help="expected span in days for timestamp unit inference")
    a = ap.parse_args()
    events = load_events(a.root, tuple(a.span))
    emb_ids = load_embeddings(a.root)[0] if (Path(a.root) / "embeddings.parquet").exists() \
        else None
    for mode in ("test", "val"):
        split = global_temporal_split(events, emb_ids, mode=mode)
        save_split(split, Path(a.out) / mode)
        print(json.dumps(describe_split(split), indent=1))


if __name__ == "__main__":
    main()
