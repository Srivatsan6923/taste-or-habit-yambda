"""AudioKNN on synthetic data: valid output, beats Random, scores never-played tracks,
strict cfg, pop_blend takes effect. Synthetic audio embeddings are cluster centroids plus
noise and users have cluster tastes, so a content model has real signal to find."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.eval.metrics import evaluate
from src.experiments.run import load_split
from src.models.audioknn import AudioKNN
from src.models.pop import Random

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth"
CACHE = Path("/tmp/cse258r_audioknn_cache")
FAST = {"data_root": str(DATA), "seed": 0, "num_threads": 1}

pytestmark = pytest.mark.skipif(not (DATA / "embeddings.parquet").exists(),
                                reason="needs data/synth (python -m src.data.synthetic)")


@pytest.fixture(scope="module")
def val():
    return load_split(str(DATA), (20, 80), "val", CACHE)


@pytest.fixture(scope="module")
def model(val):
    return AudioKNN().fit(val, **FAST)


@pytest.fixture(scope="module")
def users(val):
    return val.eval_users("listen_plus").to_numpy().astype(np.int64)


def test_shapes_and_indices(model, val, users):
    recs = model.recommend(users[:50], 100, val)
    assert recs.shape == (50, 100)
    assert recs.min() >= 0 and recs.max() < val.n_items
    assert all(len(set(r)) == 100 for r in recs)
    # pop_blend=0: an unembedded track has no content score and must never be recommended
    assert model.has_emb_[recs].all()


def test_beats_random(model, val, users):
    ours = evaluate(model.recommend(users, 10, val), users, val.targets, val.n_items, ks=(10,))
    rand = Random().fit(val, seed=0).recommend(users, 10, val)
    base = evaluate(rand, users, val.targets, val.n_items, ks=(10,))
    assert ours.means["ndcg@10"] > 5 * base.means["ndcg@10"]


def test_ranks_never_played_track_above_random(model, val):
    """Targets on tracks with zero train Listen+ plays: an ID model has nothing for them;
    a random ranking puts them at n_items / 2 on average."""
    plays = np.bincount(val.train_listens_plus.get_column("i").to_numpy(),
                        minlength=val.n_items)
    t = val.targets.filter(pl.col("target_type") == "listen_plus")
    t = t.filter(pl.Series((plays[t["i"].to_numpy()] == 0) & model.has_emb_[t["i"].to_numpy()]))
    assert t.height > 0
    scores = model.score_users(t["u"].to_numpy()).cpu().numpy()
    items = t["i"].to_numpy()
    rank = (scores > scores[np.arange(len(items)), items][:, None]).sum(axis=1)
    assert rank.mean() < 0.35 * val.n_items


def test_unknown_cfg_key_raises(val):
    with pytest.raises(TypeError, match="unexpected keyword argument 'n_neighbours'"):
        AudioKNN().fit(val, n_neighbours=10, **FAST)


def test_pop_blend_changes_results(model, val, users):
    blended = AudioKNN().fit(val, pop_blend=0.3, **FAST)
    a, b = model.recommend(users, 10, val), blended.recommend(users, 10, val)
    assert (a != b).any()
    assert np.isfinite(blended.bias_).all()  # unembedded tracks now get the popularity term


def test_report(model):
    rep = model.report()
    assert rep["embedding_dim"] == model.E_.shape[1]
    assert 0 < rep["catalog_coverage"] <= 1 and 0 <= rep["empty_history_share"] <= 1
