"""Classical models on synthetic data: valid output, sane ordering, determinism, filters.

Two datasets:
  * data/synth (the shared default): the incumbent recommender serves global popularity
    for 35% of all events, so MostPop is very hard to beat at NDCG@10 there.
  * a "habit-heavy" variant (20% recommended, 70% of organic plays are re-listens), closer
    to Yambda where personalized models beat popularity; ordering tests use this one.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.data.load import load_embeddings, load_events
from src.data.split import global_temporal_split
from src.data.synthetic import generate
from src.eval.metrics import evaluate, validate_recs
from src.models.itemknn import ItemKNN, cosine_top_n
from src.models.pop import row_topk
from src.models.base import filter_train
from src.models.tune import MODELS, fit_model, main as tune_main, tune, val_ndcg

ROOT = Path(__file__).resolve().parents[1]
SPAN = (20, 80)
FAST = {"seed": 0, "num_threads": 1}
ALL = [m for m in MODELS if m != "audioknn"]  # audioknn needs embeddings; tested in test_audioknn.py


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    d = ROOT / "data" / "synth"
    if not (d / "multi_event.parquet").exists():
        d = tmp_path_factory.mktemp("synth")
        events, emb = generate()
        events.to_parquet(d / "multi_event.parquet")
        emb.to_parquet(d / "embeddings.parquet")
    return d


@pytest.fixture(scope="session")
def val(synth_dir):
    ids, _, _ = load_embeddings(synth_dir)
    return global_temporal_split(load_events(synth_dir, SPAN), ids, mode="val")


@pytest.fixture(scope="session")
def habit(tmp_path_factory):
    d = tmp_path_factory.mktemp("habit")
    events, _ = generate(n_users=400, n_items=10_000, rec_share=0.2, repeat_prob=0.7,
                         mean_events_per_user=300, seed=1)
    events.to_parquet(d / "multi_event.parquet")
    return global_temporal_split(load_events(d, SPAN), mode="val")


@pytest.fixture(scope="session")
def fitted(val):
    return {name: fit_model(name, val, **FAST) for name in ALL}


@pytest.fixture(scope="session")
def val_scores(fitted, val):
    users = val.eval_users().to_numpy()
    return {name: val_ndcg(m, val, users) for name, m in fitted.items()}


@pytest.mark.parametrize("name", ALL)
def test_recommend_is_valid(name, fitted, val):
    users = val.eval_users().to_numpy()
    for k in (10, 100):
        recs = fitted[name].recommend(users, k, val)
        assert recs.shape == (len(users), k)
        validate_recs(recs, val.n_items, k)  # int dtype, in range, no duplicates
    assert fitted[name].recommend(users[:0], 10, val).shape == (0, 10)


@pytest.mark.parametrize("name", [n for n in ALL if n != "random"])
def test_beats_random(name, val_scores):
    assert val_scores[name] > 3 * val_scores["random"], val_scores


def test_personalized_beat_mostpop_on_habit_data(habit):
    users = habit.eval_users().to_numpy()
    score = {n: val_ndcg(fit_model(n, habit, **FAST), habit, users)
             for n in ("mostpop", "history", "itemknn")}
    assert score["history"] > score["mostpop"] and score["itemknn"] > score["mostpop"], score


def test_itemknn_beats_mostpop_recall_on_default_synth(fitted, val):
    """Even where MostPop wins NDCG@10, ItemKNN must retrieve more targets in its top 100."""
    users = val.eval_users().to_numpy()
    recall = {n: evaluate(fitted[n].recommend(users, 100, val), users, val.targets,
                          val.n_items).means["recall@100"] for n in ("mostpop", "itemknn")}
    assert recall["itemknn"] > recall["mostpop"], recall


@pytest.mark.parametrize("name", ALL)
def test_seeded_determinism(name, habit):
    users = habit.eval_users().to_numpy()[:200]
    a = fit_model(name, habit, **FAST).recommend(users, 20, habit)
    b = fit_model(name, habit, **FAST).recommend(users, 20, habit)
    np.testing.assert_array_equal(a, b)


def test_random_seed_matters(habit):
    users = habit.eval_users().to_numpy()[:50]
    a = MODELS["random"]().fit(habit, seed=0).recommend(users, 10, habit)
    b = MODELS["random"]().fit(habit, seed=1).recommend(users, 10, habit)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("name", ALL)
def test_train_filter_changes_fitted_data(name, habit):
    sizes = {f: fit_model(name, habit, f, **FAST).train_size_
             for f in ("all", "organic", "recommended")}
    assert sizes["organic"] + sizes["recommended"] == sizes["all"]
    assert sizes["organic"] != sizes["recommended"]


@pytest.mark.parametrize("name", ["decaypop", "itemknn", "ials", "bpr"])
def test_weighted_filter_changes_model(name, habit):
    users = habit.eval_users().to_numpy()
    a = fit_model(name, habit, "all", **FAST).recommend(users, 50, habit)
    b = fit_model(name, habit, "weighted:0.1", **FAST).recommend(users, 50, habit)
    assert (a != b).any()


def test_cosine_top_n_matches_dense():
    """Blocked sparse similarity equals brute-force dense cosine, even with tiny blocks."""
    rng = np.random.default_rng(0)
    X = sp.random(60, 40, density=0.15, random_state=1, format="csr") * 3
    S = cosine_top_n(X, n=5, block_budget=50).toarray()
    D = X.toarray()
    norms = np.linalg.norm(D, axis=0)
    C = (D.T @ D) / np.outer(norms, norms).clip(1e-12)
    for i in rng.choice(np.flatnonzero(norms > 0), 10, replace=False):
        top = np.sort(C[i])[::-1][:5]
        np.testing.assert_allclose(np.sort(S[i][S[i] > 0])[::-1], top[top > 0], rtol=1e-5)


def test_itemknn_chunking_does_not_change_output(habit):
    users = habit.eval_users().to_numpy()
    big = ItemKNN().fit(habit).recommend(users, 30, habit)
    small = ItemKNN().fit(habit, block_budget=5e4).recommend(users, 30, habit)
    np.testing.assert_array_equal(big, small)


def test_row_topk_fills_from_fallback():
    out = row_topk(np.array([7, 3]), np.array([0.5, 2.0]), 4, fallback=np.array([3, 1, 2, 9]))
    np.testing.assert_array_equal(out, [3, 7, 1, 2])


def test_tune_returns_config_and_trials(habit):
    best, trials = tune("decaypop", habit, n_trials=3, max_users=100)
    assert "half_life_hours" in best and len(trials) == 3 and "value" in trials


def test_tune_refuses_test_split(habit):
    habit_test = type(habit)(**{**habit.__dict__, "mode": "test"})
    with pytest.raises(ValueError):
        tune("decaypop", habit_test, n_trials=1)


def test_itemknn_history_cap_limits_similarity_input(habit):
    full = ItemKNN().fit(habit, n_neighbors=1000)
    capped = ItemKNN().fit(habit, n_neighbors=1000, max_user_items=20)
    assert capped.sim_.nnz < full.sim_.nnz
    users = habit.eval_users().to_numpy()
    validate_recs(capped.recommend(users, 10, habit), habit.n_items, 10)


def test_history_weights_reach_only_the_fallback(habit):
    """UserHistory scores the unweighted state; "weighted:w" changes its DecayPop fallback."""
    a = fit_model("history", habit, "all", **FAST)
    b = fit_model("history", habit, "weighted:0.1", **FAST)
    assert (a.history_ != b.history_).nnz == 0
    assert not np.allclose(a.pop_.scores_, b.pop_.scores_)


# ---------------------------------------------------------------- state filter, size control, config checks

def test_state_filter_changes_organic_itemknn(habit):
    """Same organic similarity, different profile -> different recommendations."""
    users = habit.eval_users().to_numpy()
    full = ItemKNN().fit(habit, "organic", state_filter="all")
    org = ItemKNN().fit(habit, "organic", state_filter="organic")
    assert (full.sim_ != org.sim_).nnz == 0
    assert full.profile_.nnz > org.profile_.nnz
    assert (full.recommend(users, 20, habit) != org.recommend(users, 20, habit)).any()


@pytest.mark.parametrize("name", ["ials", "bpr"])
def test_mf_state_recompute_changes_user_factors(name, habit):
    """Same for MF: organic-trained item factors, user factors refit on the full state."""
    users = habit.eval_users().to_numpy()
    full = fit_model(name, habit, "organic", state_filter="all", **FAST)
    org = fit_model(name, habit, "organic", state_filter="organic", **FAST)
    np.testing.assert_array_equal(full.model_.item_factors, org.model_.item_factors)
    assert (full.recommend(users, 20, habit) != org.recommend(users, 20, habit)).any()


def test_random_matched_size_and_determinism(habit):
    """random_matched has exactly organic's row count and depends only on the seed."""
    n_org = filter_train(habit, "organic").height
    a, b = (filter_train(habit, "random_matched", seed=0) for _ in range(2))
    c = filter_train(habit, "random_matched", seed=1)
    assert a.height == n_org == c.height
    assert a.equals(b) and not a.equals(c)
    assert 0 < a.get_column("is_organic").mean() < 1  # drawn from both sources


def test_random_coverage_across_chunks(habit):
    """Two chunks of users get different lists, so coverage beats one repeated list."""
    users = habit.eval_users().to_numpy()[:100]
    m = MODELS["random"]().fit(habit, seed=0)
    two = np.vstack([m.recommend(users[:50], 10, habit), m.recommend(users[50:], 10, habit)])
    one = np.vstack([m.recommend(users[:50], 10, habit)] * 2)
    assert len(np.unique(two)) > len(np.unique(one))
    np.testing.assert_array_equal(m.recommend(users[:50], 10, habit), two[:50])
    assert MODELS["random"].supports_weights is False


@pytest.mark.parametrize("name", ALL)
def test_unknown_cfg_key_raises(name, habit):
    """A typo must fail, and the message must name the key and the allowed keys."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'max_user_item'.*allowed"):
        MODELS[name]().fit(habit, max_user_item=2000)


def test_tune_cli_writes_json(synth_dir, tmp_path):
    out = tmp_path / "tuned_cfg.json"
    tune_main(["--data", str(synth_dir), "--span-days", "20", "80", "--models",
               "decaypop,itemknn,ials", "--trials", "2", "--max-users", "200", "--threads", "1",
               "--cache", str(tmp_path / "cache"), "--out", str(out)])
    best = json.loads(out.read_text())
    assert set(best) == {"decaypop", "itemknn", "ials"}
    assert "half_life_hours" in best["decaypop"] and "n_neighbors" in best["itemknn"]
    assert "seed" not in best["ials"] and "num_threads" not in best["ials"]
    for name, cfg in best.items():  # the written configs are accepted by fit()
        assert isinstance(fit_model(name, load_cached_val(tmp_path / "cache", synth_dir), **cfg,
                                    **FAST), MODELS[name])
    trials = pd.read_csv(tmp_path / "tuning_trials.csv")
    assert list(trials.columns) == ["model", "trial", "params", "ndcg@10"]
    assert len(trials) == 6 and trials["ndcg@10"].notna().all()
    json.loads(trials["params"].iloc[0])


def load_cached_val(cache: Path, synth_dir: Path):
    from src.experiments.run import load_split
    return load_split(str(synth_dir), SPAN, "val", cache)


def test_bpr_native_user_factors_refuse_other_state(habit):
    """Paper-style BPR keeps implicit's user factors, which only exist for the train data."""
    fit_model("bpr", habit, "organic", state_filter="organic", user_solve="native", **FAST)
    with pytest.raises(ValueError, match="native"):
        fit_model("bpr", habit, "organic", state_filter="all", user_solve="native", **FAST)
