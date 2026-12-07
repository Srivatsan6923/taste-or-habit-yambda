"""Data-area tests: loader unit inference, split leakage, target labelling rules."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.data.load import align_embeddings, infer_ts_multiplier, load_embeddings, load_events
from src.data.split import (DAY, describe_split, global_temporal_split, load_split,
                            save_split)

SYNTH = Path(__file__).resolve().parents[1] / "data" / "synth"
T0 = 1_000_000          # fixture time origin (seconds)
END = T0 + 10 * DAY     # last fixture event is at END - 1, so the test window is [END-DAY, END)


def _ev(uid, item, ts, organic, etype="listen", played=80.0):
    return {"uid": uid, "item_id": item, "ts": ts, "is_organic": organic, "event_type": etype,
            "played_ratio_pct": played if etype == "listen" else None,
            "track_length_seconds": 200.0 if etype == "listen" else None}


@pytest.fixture
def tiny() -> pl.DataFrame:
    """Hand-built events. Users: 1 warm, 2 warm, 3 cold (only window events)."""
    w = END - DAY  # test window start
    rows = [
        _ev(1, 10, T0, True), _ev(1, 11, T0 + 5, False, "dislike"),
        _ev(1, 10, w + 100, False), _ev(1, 10, w + 200, True),   # first is recommended
        _ev(1, 11, w + 300, True, played=60.0),                   # repeat via a dislike
        _ev(1, 12, w + 400, True, played=40.0),                   # below Listen+: no target
        _ev(1, 13, w + 500, False, "like"),                       # like target, novel
        _ev(1, 14, w - 60, True),                                 # inside the 30-min gap
        _ev(2, 20, T0 + DAY, False), _ev(2, 21, w + 10, True),
        _ev(3, 30, w + 50, True), _ev(3, 31, END - 1, True),
    ]
    df = pl.DataFrame(rows, schema={"uid": pl.Int64, "item_id": pl.Int64, "ts": pl.Int64,
                                    "is_organic": pl.Boolean, "event_type": pl.String,
                                    "played_ratio_pct": pl.Float32,
                                    "track_length_seconds": pl.Float32})
    return df.sort("uid", "ts")


@pytest.fixture(scope="module")
def synth_events() -> pl.DataFrame:
    return load_events(SYNTH, expected_span_days=(20, 80))


def _target(split, uid, item, ttype="listen_plus"):
    u, i = split.user_index[uid], split.item_index[item]
    rows = split.targets.filter((pl.col("u") == u) & (pl.col("i") == i)
                                & (pl.col("target_type") == ttype))
    return rows.row(0, named=True) if rows.height else None


# ---------- loader ----------

def test_unit_inference_both_ways():
    assert infer_ts_multiplier(0, 300 * DAY) == 1
    assert infer_ts_multiplier(0, 300 * DAY // 5) == 5
    with pytest.raises(ValueError, match="neither"):
        infer_ts_multiplier(0, 10 * DAY)


def test_load_events_converts_5s_units_and_bool(tmp_path):
    raw = pl.DataFrame({
        "uid": [1, 1, 2], "item_id": [5, 6, 5],
        "timestamp": [0, 300 * DAY // 5 // 2, 300 * DAY // 5],
        "is_organic": pl.Series([1, 0, 1], dtype=pl.Int8),
        "event_type": ["listen", "like", "listen"],
        "played_ratio_pct": [90.0, None, 10.0], "track_length_seconds": [200.0, None, 200.0]})
    raw.write_parquet(tmp_path / "multi_event.parquet")
    ev = load_events(tmp_path)
    assert ev["ts"].max() == 300 * DAY
    assert ev["is_organic"].dtype == pl.Boolean and ev["is_organic"].to_list() == [True, False,
                                                                                   True]
    assert ev.columns == ["uid", "item_id", "ts", "is_organic", "event_type",
                          "played_ratio_pct", "track_length_seconds"]


def test_load_events_synth_seconds(synth_events):
    span = (synth_events["ts"].max() - synth_events["ts"].min()) / DAY
    assert 39 < span < 41
    assert synth_events.select(pl.col("uid").is_sorted()).item()


def test_load_embeddings_and_align(synth_events):
    ids, mat, d = load_embeddings(SYNTH)
    assert mat.dtype == np.float32 and mat.shape == (len(ids), d)
    assert np.allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-4)
    split = global_temporal_split(synth_events, ids)
    aligned, has = align_embeddings(split.item_index, ids, mat)
    assert aligned.shape == (split.n_items, d) and has.sum() == len(ids)
    j = split.item_index[int(ids[7])]
    assert np.array_equal(aligned[j], mat[7])


# ---------- split on the hand-built fixture ----------

def test_window_bounds_and_gap(tiny):
    s = global_temporal_split(tiny)
    assert s.window_end == END and s.window_start == END - DAY
    assert s.cutoff_ts == s.window_start - 30 * 60
    assert s.train["ts"].max() < s.cutoff_ts
    gap_item = s.item_index[14]
    assert gap_item not in s.train["i"].to_list()
    assert gap_item not in s.targets["i"].to_list()


def test_organic_rule_is_first_event(tiny):
    s = global_temporal_split(tiny)
    t = _target(s, 1, 10)
    assert t["is_organic"] is False and t["first_ts"] == END - DAY + 100
    assert t["is_repeat"] is True


def test_repeat_counts_any_train_event_type(tiny):
    s = global_temporal_split(tiny)
    assert _target(s, 1, 11)["is_repeat"] is True     # only a train dislike before
    assert _target(s, 2, 21)["is_repeat"] is False


def test_positive_definitions(tiny):
    s = global_temporal_split(tiny)
    assert _target(s, 1, 12) is None                   # 40% played is not Listen+
    like = _target(s, 1, 13, "like")
    assert like is not None and like["is_organic"] is False and like["is_repeat"] is False
    assert _target(s, 1, 13) is None


def test_n_events_counts_window_replays(tiny):
    s = global_temporal_split(tiny)
    assert _target(s, 1, 10)["n_events"] == 2            # two Listen+ plays of item 10
    assert _target(s, 1, 11)["n_events"] == 1
    assert _target(s, 1, 13, "like")["n_events"] == 1
    d = describe_split(s)
    lp = s.targets.filter(pl.col("target_type") == "listen_plus")
    assert d["n_window_listen_plus_events"] == lp.height + 1
    assert d["window_listen_plus_events_per_pair"] == pytest.approx((lp.height + 1) / lp.height)


def test_cold_users_excluded(tiny):
    s = global_temporal_split(tiny)
    assert s.user_index[3] not in s.targets["u"].to_list()
    assert s.meta["n_cold_users_dropped"] == 1
    assert 3 in s.user_index                            # still indexed, just not evaluated


def test_contiguous_maps_include_embedding_only_items(tiny):
    s = global_temporal_split(tiny, embedding_item_ids=np.array([999, 10]))
    assert sorted(s.item_index.values()) == list(range(s.n_items))
    assert sorted(s.user_index.values()) == list(range(s.n_users))
    assert 999 in s.item_index and s.n_items == tiny["item_id"].n_unique() + 1
    for frame in (s.train, s.targets):
        assert frame["u"].dtype == pl.Int32 and frame["i"].dtype == pl.Int32


# ---------- split on synthetic data ----------

def test_synth_leakage_and_window(synth_events):
    s = global_temporal_split(synth_events)
    assert s.train["ts"].max() < s.cutoff_ts
    assert s.train_listens_plus["ts"].max() < s.cutoff_ts
    assert s.targets["first_ts"].min() >= s.window_start
    assert s.targets["first_ts"].max() < s.window_end
    assert s.window_start - s.cutoff_ts == 30 * 60
    assert s.train_listens_plus["is_organic"].dtype == pl.Boolean
    warm = set(s.train["u"].unique().to_list())
    assert set(s.targets["u"].unique().to_list()) <= warm
    assert s.targets.select("u", "i", "target_type").is_duplicated().sum() == 0


def test_val_precedes_test(synth_events):
    test = global_temporal_split(synth_events, mode="test")
    val = global_temporal_split(synth_events, mode="val")
    assert val.cutoff_ts < test.cutoff_ts
    assert val.window_end <= test.cutoff_ts             # val window is inside test's train
    assert val.window_start - val.cutoff_ts == 30 * 60
    assert val.window_end - val.window_start == DAY
    assert val.train["ts"].max() < val.cutoff_ts
    assert val.item_index == test.item_index            # same id space for tuning
    with pytest.raises(ValueError):
        global_temporal_split(synth_events, mode="dev")


def test_save_load_roundtrip(synth_events, tmp_path):
    s = global_temporal_split(synth_events, mode="val")
    save_split(s, tmp_path / "split")
    r = load_split(tmp_path / "split")
    assert r.targets.equals(s.targets) and r.train.equals(s.train)
    assert r.item_index == s.item_index and r.cutoff_ts == s.cutoff_ts and r.mode == "val"
    assert describe_split(r) == describe_split(s)


def test_eda_runs_and_writes_figures(synth_events, tmp_path):
    from src.eda.eda import run_all
    val = global_temporal_split(synth_events, mode="val")
    tables = run_all(synth_events, global_temporal_split(synth_events), tmp_path, val)
    assert len(tables) == 9
    assert all(Path(t.attrs["figure"]).exists() for t in tables.values())
    assert tables["h_window_val"].attrs["window"] == "val"
    assert tables["h_window_test"].attrs["window"] == "test"
    assert tables["h_window_val"].attrs["figure"] != tables["h_window_test"].attrs["figure"]
    assert abs(tables["h_window_test"].loc["all", "total_pct"] - 100) < 1e-6
    assert tables["h_window_test"].attrs["listen_plus_events_per_target"] >= 1


def test_eda_import_keeps_backend():
    """Importing eda must not force Agg, or the notebook loses inline figures."""
    import subprocess
    import sys
    code = ("import matplotlib; matplotlib.use('pdf'); import src.eda.eda; "
            "print(matplotlib.get_backend())")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1], check=True).stdout
    assert out.strip() == "pdf"
