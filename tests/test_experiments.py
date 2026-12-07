"""Experiments area: runner end to end, report tables, ranker validity.

Runs on a 200-user synthetic dataset (same generator as data/synth) so the whole file stays
within a couple of CPU minutes. Models whose modules are missing are skipped by the runner,
so these tests pass whatever subset of the model zoo exists.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.data.synthetic import generate
from src.experiments import registry, report, run

FAST_CFG = ["ials.iterations=3", "bpr.iterations=5",
            "sasrec.epochs=1", "sasrec.dim=16", "sasrec.max_len=50", "sasrec.val_users=100",
            "sid_sasrec.epochs=1", "sid_sasrec.dim=16", "sid_sasrec.max_len=50",
            "sid_sasrec.val_users=100", "sid_only_sasrec.epochs=1", "sid_only_sasrec.dim=16",
            "sid_only_sasrec.max_len=50", "sid_only_sasrec.val_users=100",
            'ranker.retrievers=["itemknn","history","decaypop"]',
            'ranker.lgb_params={"n_estimators": 30}']
MODELS = "mostpop,decaypop,history,itemknn,ials,bpr,sasrec,sid_sasrec,sid_only_sasrec,ranker"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth200")
    events, emb = generate(n_users=200, n_items=3000, mean_events_per_user=250, seed=1)
    events.to_parquet(out / "multi_event.parquet", index=False)
    emb.to_parquet(out / "embeddings.parquet", index=False)
    return out


@pytest.fixture(scope="module")
def results_dir(data_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    run.main(["--data", str(data_dir), "--span-days", "20", "80", "--models", MODELS,
              "--filters", "all,organic", "--out", str(out),
              "--threads", "1", "--cfg", *FAST_CFG])
    return out


def ran_models(results_dir) -> set[str]:
    return {json.loads(p.read_text())["model"] for p in results_dir.glob("*__test.json")}


def test_registry_reports_missing_module():
    specs, missing = registry.available(["mostpop", "no_such_model"])
    assert [s.name for s in specs] == ["mostpop"]
    assert "not in registry" in missing["no_such_model"]


def test_call_with_supported_drops_runner_keys_only():
    def strict(split, train_filter, alpha=1):
        return alpha
    assert registry.call_with_supported(strict, None, "all", alpha=2, seed=0) == 2


def test_runner_writes_result_files(results_dir):
    assert {"mostpop", "decaypop"} <= ran_models(results_dir)
    rec = json.loads((results_dir / "mostpop__all__test.json").read_text())
    assert set(rec["subsets"]) == set(run.SUBSETS)
    assert 0 <= rec["subsets"]["all"]["means"]["ndcg@10"] <= 1
    assert rec["fit_s"] >= 0 and rec["peak_rss_mb"] > 0
    z = np.load(results_dir / "recs" / "mostpop__all__test.npz")
    assert z["recs"].shape == (len(z["users"]), 100)


def test_weighted_filter_runs_for_weight_aware_models(results_dir, data_dir):
    run.main(["--data", str(data_dir), "--span-days", "20", "80", "--models", "mostpop",
              "--filters", "weighted:0.5", "--out", str(results_dir)])
    assert (results_dir / "mostpop__weighted-0.5__test.json").exists()


def test_rerun_skips_completed(results_dir, data_dir, capsys):
    run.main(["--data", str(data_dir), "--span-days", "20", "80", "--models", "mostpop",
              "--out", str(results_dir)])
    assert "[done] mostpop__all__test" in capsys.readouterr().out


def test_report_tables_build(results_dir):
    tables = report.build_all(results_dir, n_boot=50)
    main = tables["main_benchmark"]
    assert ("ndcg@10", "delta") in main.columns and "mostpop" in main.index
    grid = tables["organic_grid_ndcg10"]
    assert list(grid.columns) == list(report.SUBSETS)
    assert ("mostpop", "organic") in grid.index
    assert (tables["imitation_index"]["imitation_index"] > 0).all()
    assert len(tables["paired_tests"]) >= 1
    assert "### main_benchmark" in report.to_markdown(tables)
    if "ranker" in ran_models(results_dir):
        vs = tables["ranker_vs_best_retriever"]
        assert set(vs["subset"]) >= {"repeat", "novel"}
        assert vs["best_retriever"].isin(["itemknn", "history", "decaypop"]).all()


def test_ranker_returns_valid_indices(data_dir, tmp_path):
    pytest.importorskip("lightgbm")
    from src.models.ranker import LambdaRanker
    test = run.load_split(str(data_dir), (20, 80), "test", tmp_path)
    val = run.load_split(str(data_dir), (20, 80), "val", tmp_path)
    names = ["itemknn", "history", "decaypop"]
    _, missing = registry.available(names)
    names = [n for n in names if n not in missing]
    if not names:
        pytest.skip("no retriever importable")
    m = LambdaRanker().fit(test, "all", val_split=val, retrievers=tuple(names),
                           num_threads=1, lgb_params={"n_estimators": 30})
    users = test.eval_users().to_numpy()[:50]
    recs = m.recommend(users, 100, test)
    assert recs.shape == (50, 100)
    assert recs.min() >= 0 and recs.max() < test.n_items
    assert all(len(np.unique(r)) == 100 for r in recs)
    assert set(m.report()["feature_importance_gain"]) >= {"pop_all", "ui_plays"}


def test_feature_groups_are_total_and_disjoint():
    from src.models import ranker as R
    listed = [c for cols in R.FEATURE_GROUPS.values() for c in cols]
    assert len(listed) == len(set(listed))                       # disjoint
    cand_cols = ["rank_itemknn", "score_itemknn", "rank_sasrec", "n_retrievers", "pop_all",
                 "pop_organic", "pop_lastday", "item_organic_share", "ui_plays",
                 "ui_hours_since", "user_n_plays", "user_organic_share"]
    assert {R.feature_group(c) for c in cand_cols} == set(R.ALL_GROUPS)   # total
    with pytest.raises(KeyError):
        R.feature_group("brand_new_feature")
    assert R.parse_groups("habit") == ("retrieval", "habit")     # retrieval always on
    assert R.parse_groups(None) == R.ALL_GROUPS
    with pytest.raises(ValueError):
        R.parse_groups(["habbit"])


def test_ranker_feature_mapping_covers_built_features(data_dir, tmp_path):
    """Every column add_features builds maps to a group, and a retrieval-only ranker
    trains on retrieval columns alone."""
    pytest.importorskip("lightgbm")
    from src.models.ranker import LambdaRanker, feature_group
    _, missing = registry.available(["history", "decaypop"])
    if missing:
        pytest.skip(f"retriever missing: {missing}")
    test = run.load_split(str(data_dir), (20, 80), "test", tmp_path)
    val = run.load_split(str(data_dir), (20, 80), "val", tmp_path)
    kw = dict(val_split=val, retrievers=("history", "decaypop"), num_threads=1,
              lgb_params={"n_estimators": 10})
    full = LambdaRanker().fit(test, "all", **kw)
    assert {feature_group(c) for c in full.features_} == {"retrieval", "habit", "popularity",
                                                          "source"}
    m = LambdaRanker().fit(test, "all", feature_groups=["retrieval"], **kw)
    assert m.features_ and all(feature_group(c) == "retrieval" for c in m.features_)
    assert set(m.features_) < set(full.features_)
    assert m.report()["feature_groups"] == ["retrieval"]
    assert m.recommend(test.eval_users().to_numpy()[:10], 10, test).shape == (10, 10)


def test_ablation_and_representation_tables(results_dir, data_dir):
    """A tagged ranker arm must not overwrite the untagged full run in the shared tables."""
    if "ranker" not in ran_models(results_dir):
        pytest.skip("ranker did not run")
    run.main(["--data", str(data_dir), "--span-days", "20", "80", "--models", "ranker",
              "--filters", "all", "--out", str(results_dir), "--threads", "1",
              "--tag", "fg-retrieval", "--cfg", *FAST_CFG, 'ranker.feature_groups=["retrieval"]'])
    assert (results_dir / "ranker__all__test__fg-retrieval.json").exists()
    records = evalio_records(results_dir)
    full = json.loads((results_dir / "ranker__all__test.json").read_text())
    assert report.index_records(records)[("ranker", "all")]["cfg"] == full["cfg"]
    abl = report.ranker_feature_ablation(records, n_boot=50)
    assert list(abl.index) == ["retrieval", "retrieval+habit+popularity+source (full)"]
    assert abl.loc["retrieval", ("", "tag")] == "fg-retrieval"
    assert 0 <= abl.loc["retrieval", ("all", "p_holm")] <= 1
    assert np.isnan(abl.loc["retrieval+habit+popularity+source (full)", ("all", "p_holm")])
    rep = report.representation_table(records, n_boot=50)
    assert set(rep["model"]) == {m for _, m in report.REPRESENTATIONS} & ran_models(results_dir)
    assert list(rep.columns) == ["model", "all", "repeat", "novel", "tail", "coverage@100"]
    tables = report.build_all(results_dir, n_boot=50)
    assert {"ranker_feature_ablation", "representation"} <= set(tables)


def evalio_records(results_dir):
    from src.experiments.evalio import load_results
    return load_results(results_dir, "test")


def test_ranker_uses_retriever_cfg_and_fixed_sasrec_epochs(data_dir, tmp_path):
    """Val-side SASRec must not early-stop on the ranker's own labels, and
    retrievers must run with the standalone configs."""
    pytest.importorskip("lightgbm")
    from src.models.ranker import LambdaRanker
    _, missing = registry.available(["sasrec", "decaypop"])
    if missing:
        pytest.skip(f"retriever missing: {missing}")
    test = run.load_split(str(data_dir), (20, 80), "test", tmp_path)
    val = run.load_split(str(data_dir), (20, 80), "val", tmp_path)
    rcfg = {"sasrec": {"dim": 16, "max_len": 50, "n_heads": 1, "n_layers": 1, "batch_size": 32,
                       "n_inbatch_neg": 128, "n_uniform_neg": 128, "device": "cpu", "epochs": 9},
            "decaypop": {"half_life_hours": 12.0}}
    m = LambdaRanker().fit(test, "organic", val_split=val, retrievers=("sasrec", "decaypop"),
                           retriever_cfg=rcfg, sasrec_epochs=2, num_threads=1,
                           results_dir=str(tmp_path), lgb_params={"n_estimators": 20})
    assert m.val_early_stopped_ == {"sasrec": False}
    sas = m.retrievers_["sasrec"]
    assert sas.cfg.dim == 16 and len(sas.history) == 2 and sas.early_stopped is False
    assert (sas.train_filter, sas.state_filter) == ("organic", "all")
    used = m.report()["retriever_cfg"]
    assert used["decaypop"]["half_life_hours"] == 12.0
    assert used["sasrec"]["epochs"] == 2 and used["sasrec"]["early_stop"] is False
    recs = m.recommend(test.eval_users().to_numpy()[:20], 10, test)
    assert recs.shape == (20, 10)


def test_ranker_fixed_epochs_reads_standalone_run(tmp_path):
    from src.models.ranker import fixed_epochs
    from src.models.sasrec import SASRecConfig
    rec = {"split_key": "abc", "model_report": {"best_epoch": 4}}
    (tmp_path / "sasrec__weighted-0.5__test.json").write_text(json.dumps(rec))
    args = ("sasrec", "weighted:0.5", {})
    assert fixed_epochs(*args, 7, str(tmp_path), "abc") == 7           # explicit override
    assert fixed_epochs(*args, None, str(tmp_path), "abc") == 4        # standalone choice
    assert fixed_epochs(*args, None, str(tmp_path), "other") == SASRecConfig.epochs
    assert fixed_epochs("sasrec", "all", {"epochs": 5}, None, str(tmp_path), "abc") == 5


def test_itemknn_pair_scores_match_dense_under_tiny_budget():
    import scipy.sparse as sp
    from src.models.ranker import itemknn_pair_scores

    class Knn:  # profile_ @ sim_, as ItemKNN exposes them
        profile_ = sp.random(30, 40, density=0.2, format="csr", random_state=0)
        sim_ = sp.random(40, 40, density=0.1, format="csr", random_state=1)
        block_budget = 5.0   # forces many chunks
    users = np.arange(0, 30, 2)
    cand = np.random.default_rng(0).integers(0, 40, (len(users), 7))
    dense = (Knn.profile_ @ Knn.sim_).toarray()[users[:, None], cand]
    np.testing.assert_allclose(itemknn_pair_scores(Knn, users, cand), dense, rtol=1e-6)


def test_reeval_rewrites_from_saved_recs(results_dir, data_dir):
    before = json.loads((results_dir / "mostpop__all__test.json").read_text())
    run.main(["--data", str(data_dir), "--span-days", "20", "80", "--out", str(results_dir),
              "--subsets", "all,tail", "--reeval"])
    after = json.loads((results_dir / "mostpop__all__test.json").read_text())
    assert set(after["subsets"]) == {"all", "tail"}
    assert after["subsets"]["all"]["means"] == before["subsets"]["all"]["means"]


def test_tail_items_is_outside_short_head():
    pop = np.array([100, 50, 10, 5, 1, 0])
    assert run.tail_items(pop, 0.8).tolist() == [False, False, True, True, True, True]
