"""Eval area tests: hand-computed metrics on a toy case, subsets, CIs, sanity checks, speed."""
import json
import time

import matplotlib
import numpy as np
import polars as pl
import pytest

from src.data.types import Split
from src.eval import plots, sanity
from src.eval.metrics import (EvalResult, bootstrap_ci, compare, evaluate, gini, holm,
                              paired_bootstrap, results_table, slice_table)
from src.experiments import evalio, report

matplotlib.use("Agg")
N_ITEMS = 10
LOG2_3 = np.log2(3)  # 1.58496; discounts by rank: 1, 1/1.585 = 0.63093, 1/2 = 0.5, 1/log2(5) = 0.43068


def make_targets(rows):
    """rows: (u, i, is_organic, is_repeat) -> targets frame in Split.targets' schema."""
    u, i, org, rep = zip(*rows)
    return pl.DataFrame({"u": u, "i": i, "target_type": ["listen_plus"] * len(u),
                         "is_organic": org, "is_repeat": rep, "first_ts": [0] * len(u)},
                        schema_overrides={"u": pl.Int32, "i": pl.Int32})


@pytest.fixture
def toy():
    """User 0: T={1,2}; user 1: T={3..7} (|T|=5 > k=4); user 2: T={9}; user 3: no targets."""
    targets = make_targets([
        (0, 1, True, False), (0, 2, False, True),
        *[(1, i, False, i % 2 == 0) for i in (3, 4, 5, 6, 7)],
        (2, 9, True, False),
    ])
    split = Split(n_users=4, n_items=N_ITEMS, user_index={}, item_index={},
                  train=pl.DataFrame(), train_listens_plus=pl.DataFrame(), targets=targets,
                  cutoff_ts=0, window_start=0, window_end=1)
    users = np.array([0, 1, 2, 3])
    recs = np.array([[1, 5, 2, 7],
                     [0, 3, 4, 8],
                     [0, 1, 2, 3],
                     [9, 6, 0, 1]])  # user 3 has no targets: excluded from every metric
    return split, users, recs


def test_toy_ndcg_recall_by_hand(toy):
    split, users, recs = toy
    r = evaluate(recs, users, split.targets, N_ITEMS, ks=(2, 4))
    assert r.users.tolist() == [0, 1, 2]
    idcg2 = 1 + 1 / LOG2_3                       # 1.63093 (two ideal hits)
    idcg4 = idcg2 + 1 / 2 + 1 / np.log2(5)       # 2.56161 (four ideal hits, |T_1| = 5 > 4)
    # user 0, recs [1, 5, 2, 7], T={1,2}: @2 hits at rank 1 -> DCG 1;  @4 also rank 3 -> 1 + 1/2
    # user 1, recs [0, 3, 4, 8], T={3..7}: hits at ranks 2, 3 -> DCG@2 0.63093, DCG@4 1.13093
    # user 2: no hits -> 0
    np.testing.assert_allclose(r.per_user["ndcg@2"], [1 / idcg2, (1 / LOG2_3) / idcg2, 0])
    np.testing.assert_allclose(r.per_user["ndcg@4"], [1.5 / idcg2, (1 / LOG2_3 + 0.5) / idcg4, 0])
    # Recall = hits / |T_u|: user 0 1/2 then 2/2; user 1 1/5 then 2/5 (|T_u| > k case)
    np.testing.assert_allclose(r.per_user["recall@2"], [0.5, 0.2, 0])
    np.testing.assert_allclose(r.per_user["recall@4"], [1.0, 0.4, 0])
    assert r.means["ndcg@4"] == pytest.approx((0.919721 + 0.441493) / 3, abs=1e-6)


def test_recall_min_k_denominator(toy):
    split, users, recs = toy
    r = evaluate(recs, users, split.targets, N_ITEMS, ks=(2, 4), recall_denominator="min_k")
    # user 1: 1 / min(5, 2) and 2 / min(5, 4); |T_u| < k users are unchanged
    np.testing.assert_allclose(r.per_user["recall@2"], [0.5, 0.5, 0])
    np.testing.assert_allclose(r.per_user["recall@4"], [1.0, 0.5, 0])


def test_multiplicity_by_hand():
    """User 0: item 1 played 3 times, item 2 once (|T| = 4 events); user 2: item 9 twice."""
    t = make_targets([(0, 1, True, False), (0, 2, False, True), (2, 9, True, False)]) \
        .with_columns(pl.Series("n_events", [3, 1, 2], dtype=pl.Int32))
    recs, users = np.array([[1, 5, 2, 7], [0, 1, 2, 3]]), np.array([0, 2])
    r = evaluate(recs, users, t, N_ITEMS, ks=(2, 4), multiplicity=True)
    # user 0, recs [1, 5, 2, 7]: binary hits at ranks 1 and 3 (item 1 counts once, not 3x)
    # @2: DCG 1, IDCG over min(4, 2) = 2 ideal hits = 1.63093; @4: DCG 1.5, IDCG 4 hits 2.56161
    idcg2, idcg4 = 1 + 1 / LOG2_3, 1 + 1 / LOG2_3 + 0.5 + 1 / np.log2(5)
    np.testing.assert_allclose(r.per_user["ndcg@2"], [1 / idcg2, 0])
    np.testing.assert_allclose(r.per_user["ndcg@4"], [1.5 / idcg4, 0])
    np.testing.assert_allclose(r.per_user["recall@2"], [1 / 4, 0])   # hits / sum n_events
    np.testing.assert_allclose(r.per_user["recall@4"], [2 / 4, 0])
    assert r.meta["n_targets"] == 6 and r.meta["multiplicity"] is True
    mk = evaluate(recs, users, t, N_ITEMS, ks=(2, 4), multiplicity=True, recall_denominator="min_k")
    np.testing.assert_allclose(mk.per_user["recall@2"], [1 / 2, 0])  # 1 / min(4, 2)
    distinct = evaluate(recs, users, t, N_ITEMS, ks=(4,))
    np.testing.assert_allclose(distinct.per_user["ndcg@4"], [1.5 / idcg2, 0])  # 2 ideal hits
    with pytest.raises(ValueError, match="n_events"):
        evaluate(recs, users, t.drop("n_events"), N_ITEMS, ks=(2,), multiplicity=True)


def test_2x2_subsets(toy):
    split, users, recs = toy
    ev = lambda s: evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset=s)  # noqa: E731
    assert ev("organic_novel").users.tolist() == [0, 2]
    assert ev("recommended_repeat").users.tolist() == [0, 1]   # user 0 item 2; user 1 items 4, 6
    rn = ev("recommended_novel")                               # user 1: T = {3, 5, 7}
    assert rn.users.tolist() == [1]
    np.testing.assert_allclose(rn.per_user["ndcg@2"], [(1 / LOG2_3) / (1 + 1 / LOG2_3)])
    with pytest.raises(ValueError, match="no user"):
        ev("organic_repeat")                                   # no organic repeat in the toy
    cells = ["organic_novel", "recommended_repeat", "recommended_novel"]
    assert sum(ev(c).meta["n_targets"] for c in cells) == split.targets.height


def test_holm_known_values():
    # sorted p: .01, .03, .04, .5 (m = 4): x4 = .04, x3 = .09, x2 = .08 -> .09 (monotone), x1 = .5
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, np.nan, 0.5]),
                               [0.04, 0.09, 0.09, np.nan, 0.5])
    np.testing.assert_allclose(holm([0.6, 0.9]), [1.0, 1.0])  # 1.2 capped at 1; 0.9 lifted to 1


def test_coverage_counts_only_evaluated_users(toy):
    split, users, recs = toy
    r = evaluate(recs, users, split.targets, N_ITEMS, ks=(2, 4))
    assert r.means["coverage@2"] == pytest.approx(4 / 10)  # {1,5} | {0,3} | {0,1}
    assert r.means["coverage@4"] == pytest.approx(8 / 10)  # user 3's items 9, 6 not counted


def test_subsets(toy):
    split, users, recs = toy
    org = evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset="organic")
    assert org.users.tolist() == [0, 2]  # user 1 has no organic target
    np.testing.assert_allclose(org.per_user["ndcg@2"], [1.0, 0.0])  # user 0: T={1}, hit at rank 1
    rec = evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset="recommended")
    assert rec.users.tolist() == [0, 1]
    assert evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset="repeat").users.tolist() == [0, 1]
    assert evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset="novel").users.tolist() == [0, 1, 2]
    only_9 = evaluate(recs, users, split.targets, N_ITEMS, ks=(2,),
                      subset=lambda t: t.filter(pl.col("i") == 9))
    assert only_9.users.tolist() == [2]
    with pytest.raises(ValueError):
        evaluate(recs, users, split.targets, N_ITEMS, subset="bogus")


def test_beyond_accuracy_and_json(toy, tmp_path):
    split, users, recs = toy
    r = evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), item_pop=np.arange(N_ITEMS),
                 meta={"model": "toy", "train_filter": "all"})
    assert r.per_user["logpop@2"][0] == pytest.approx(np.log1p([1, 5]).mean())
    assert 0 < r.means["gini@2"] < 1
    assert gini(np.ones(4)) == 0 and gini([0, 0, 0, 4]) == pytest.approx(0.75)
    back = EvalResult.from_json(r.to_json(tmp_path / "toy.json"))
    assert EvalResult.from_json(tmp_path / "toy.json").means == r.means == back.means
    np.testing.assert_array_equal(back.users, r.users)
    assert back.label == "toy/all"


def test_bootstrap_deterministic():
    x = np.random.default_rng(1).random(500)
    a, b = bootstrap_ci(x, seed=3), bootstrap_ci(x, seed=3)
    assert a == b and a.lo < a.mean < a.hi
    assert bootstrap_ci(x, seed=4) != a


def test_paired_bootstrap_sign():
    rng = np.random.default_rng(0)
    base = rng.random(2000)
    better = base + 0.01 + 0.01 * rng.standard_normal(2000)
    up = paired_bootstrap(better, base)
    assert up.diff > 0 and up.lo > 0 and up.p < 0.01
    down = paired_bootstrap(base, better)
    assert down.diff < 0 and down.hi < 0
    assert paired_bootstrap(base, base).p == 1.0


def test_tables(toy):
    split, users, recs = toy
    runs = [evaluate(recs, users, split.targets, N_ITEMS, ks=(2, 4), meta={"model": m})
            for m in ("a", "b")]
    tab = results_table(runs, ["ndcg@2", "coverage@2"], n=200)
    assert list(tab.index) == ["a", "b"]
    assert tab.loc["a", "ndcg@2"].count("[") == 1 and "[" not in tab.loc["a", "coverage@2"]
    org = [evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset="organic", meta={"model": m})
           for m in ("a", "b")]
    grid = slice_table({"all": runs, "organic": org}, "ndcg@2", n=200)
    assert grid.shape == (2, 2) and list(grid.columns) == ["all", "organic"]
    assert compare(runs[0], runs[1], "ndcg@2").p == 1.0
    with pytest.raises(ValueError):
        compare(runs[0], org[0], "ndcg@2")


def test_sanity_checks(toy):
    split, users, recs = toy
    eu = split.eval_users().to_numpy()
    assert sanity.check_oracle(eu, split.targets, N_ITEMS, k=4).passed
    assert sanity.check_recs(recs, N_ITEMS).passed
    assert not sanity.check_recs(np.array([[1, 10]]), N_ITEMS).passed   # out of range
    assert not sanity.check_recs(np.array([[-1, 2]]), N_ITEMS).passed
    assert not sanity.check_recs(np.array([[3, 3]]), N_ITEMS).passed    # duplicate
    with pytest.raises(AssertionError):
        sanity.check_recs(np.array([[3, 3]]), N_ITEMS).require()
    with pytest.raises(ValueError):
        evaluate(np.array([[1, 1], [0, 3], [0, 1], [2, 3]]), users, split.targets, N_ITEMS, ks=(2,))
    a = evaluate(recs, users, split.targets, N_ITEMS, ks=(2,))
    b = evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset="organic")
    assert sanity.check_same_users([a, a]).passed and not sanity.check_same_users([a, b]).passed
    assert len(sanity.report([sanity.check_recs(recs, N_ITEMS)])) == 1


def test_random_near_zero_and_oracle_at_scale():
    rng = np.random.default_rng(0)
    n_users, n_items = 2000, 5000
    rows = [(u, i, bool(rng.random() < 0.5), False)
            for u in range(n_users) for i in rng.choice(n_items, rng.integers(1, 30), replace=False)]
    t = make_targets(rows)
    users = np.arange(n_users)
    assert sanity.check_random(users, t, n_items, k=10).passed
    assert sanity.check_oracle(users, t, n_items, k=10).passed  # mix of |T_u| <= k and > k


def test_plots_smoke(toy):
    split, users, recs = toy
    pop = np.arange(N_ITEMS)
    runs = {sub: [evaluate(recs, users, split.targets, N_ITEMS, ks=(2,), subset=sub,
                           item_pop=pop, meta={"model": m}) for m in ("a", "b")]
            for sub in ("organic", "recommended")}
    plots.plot_model_comparison(runs["organic"], "ndcg@2", n=50)
    plots.plot_subset_bars(runs, "ndcg@2", n=50)
    plots.plot_popularity_bias(runs["organic"], k=2, n=50)
    matplotlib.pyplot.close("all")


@pytest.fixture(scope="module")
def synth_split():
    from pathlib import Path
    from src.data.load import load_events
    from src.data.split import global_temporal_split
    root = Path(__file__).resolve().parents[1] / "data" / "synth"
    if not (root / "multi_event.parquet").exists():
        pytest.skip("synthetic data not generated")
    return global_temporal_split(load_events(root, expected_span_days=(20, 80)))


def test_on_synthetic_split(synth_split):
    s = synth_split
    users = s.eval_users().to_numpy()
    pop = np.bincount(s.train_listens_plus.get_column("i").to_numpy(), minlength=s.n_items)
    most_pop = np.tile(np.argsort(-pop, kind="stable")[:100], (len(users), 1))
    rnd = sanity.random_recs(len(users), s.n_items, 100, seed=0)
    runs = {name: evaluate(r, users, s.targets, s.n_items, item_pop=pop, meta={"model": name})
            for name, r in (("pop", most_pop), ("random", rnd))}
    assert sanity.check_same_users(list(runs.values())).passed
    assert sanity.check_oracle(users, s.targets, s.n_items, k=100).passed
    assert sanity.check_random(users, s.targets, s.n_items, k=100).passed
    assert compare(runs["pop"], runs["random"], "ndcg@100").diff > 0
    assert runs["pop"].means["logpop@10"] > runs["random"].means["logpop@10"]
    org = evaluate(most_pop, users, s.targets, s.n_items, subset="organic").users
    rec = evaluate(most_pop, users, s.targets, s.n_items, subset="recommended").users
    np.testing.assert_array_equal(np.union1d(org, rec), np.sort(users))


def test_speed_10k_users_k100_1m_items():
    rng = np.random.default_rng(0)
    n_users, n_items, k = 10_000, 1_000_000, 100
    u = np.repeat(np.arange(n_users), 50)
    t = pl.DataFrame({"u": u.astype(np.int32), "i": rng.integers(0, n_items, len(u)).astype(np.int32),
                      "target_type": "listen_plus", "is_organic": rng.random(len(u)) < 0.5,
                      "is_repeat": False, "first_ts": 0})
    recs = (np.arange(k) * 9973 + rng.integers(0, n_items, (n_users, 1))) % n_items  # distinct rows
    start = time.perf_counter()
    r = evaluate(recs, np.arange(n_users), t, n_items, ks=(10, 100), item_pop=rng.integers(0, 50, n_items))
    elapsed = time.perf_counter() - start
    print(f"evaluate 10K x 100 over 1M items: {elapsed:.3f}s")
    assert r.meta["n_users"] == n_users and elapsed < 5.0


# ---------- report / evalio (results files written by hand) ----------

def _write_run(root, stem, users, values, split_key=None, recs=None, n_items=N_ITEMS):
    """A runner-format record: json + per-user npz (+ recs npz) for subsets all/organic/recommended."""
    model, filt, mode = stem.split("__")
    users = np.asarray(users)
    per = {s: {"users": users, "ndcg@10": np.asarray(v, dtype=np.float32)}
           for s, v in values.items()}
    (root / "peruser").mkdir(parents=True, exist_ok=True)
    evalio.save_per_user(root / "peruser" / f"{stem}.npz", per)
    if recs is not None:
        (root / "recs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(root / "recs" / f"{stem}.npz", users=users, recs=recs)
    rec = {"model": model, "train_filter": filt, "split": mode, "seed": 0, "n_items": n_items,
           "subsets": {s: {"means": {"ndcg@10": float(np.mean(v))}} for s, v in values.items()}}
    if split_key is not None:
        rec["split_key"] = split_key
    (root / f"{stem}.json").write_text(json.dumps(rec))


def test_load_results_filters_split_key(tmp_path, capsys):
    v = {"all": [0.1, 0.2]}
    _write_run(tmp_path, "mostpop__all__test", [0, 1], v, split_key="real")
    _write_run(tmp_path, "itemknn__all__test", [0, 1], v, split_key="synth")
    _write_run(tmp_path, "bpr__all__test", [0, 1], v)                       # no key: legacy
    assert len(evalio.load_results(tmp_path, "test")) == 3
    kept = evalio.load_results(tmp_path, "test", split_key="real")
    assert [r["model"] for r in kept] == ["mostpop"]
    out = capsys.readouterr().out
    assert "itemknn__all__test" in out and "bpr__all__test" in out and "WARNING" in out


def test_paired_raises_on_different_users(tmp_path):
    _write_run(tmp_path, "a__all__test", [0, 1, 2], {"all": [0.1, 0.2, 0.3]})
    _write_run(tmp_path, "b__all__test", [0, 1, 3], {"all": [0.1, 0.2, 0.3]})
    _write_run(tmp_path, "c__all__test", [0, 1, 2], {"all": [0.0, 0.1, 0.2]})
    r = {x["model"]: x for x in evalio.load_results(tmp_path)}
    with pytest.raises(ValueError, match="different users"):
        report.paired(r["a"], r["b"], "all", "ndcg@10", 50)
    t = report.paired(r["a"], r["c"], "all", "ndcg@10", 50)
    assert t["n_users"] == 3 and t["diff"] == pytest.approx(0.1)


def test_imitation_relative_to_mostpop_and_rank_agreement(tmp_path):
    rng = np.random.default_rng(0)
    users = np.arange(200)
    org = rng.random(200)
    for m, scale in (("mostpop", 1.0), ("decaypop", 1.5), ("itemknn", 3.0), ("sasrec", 2.0),
                     ("ials", 2.5)):   # index ~ 2 * scale; both slices order models by scale
        _write_run(tmp_path, f"{m}__all__test", users,
                   {"organic": scale * org, "recommended": scale ** 2 * (2 * org + 0.01)})
    recs = evalio.load_results(tmp_path)
    imi = report.imitation_index(recs, n_boot=200)
    assert imi.loc[("mostpop", "all"), "relative_to_mostpop"] == pytest.approx(1.0)
    row = imi.loc[("itemknn", "all")]
    assert row["relative_to_mostpop"] == pytest.approx(3.0)       # index_itemknn / index_mostpop
    assert row["rel_lo"] <= row["relative_to_mostpop"] <= row["rel_hi"]
    ra = report.rank_agreement(recs, n_boot=100)
    assert ra.loc["all", "n_models"] == 4                        # mostpop dropped for decaypop
    assert ra.loc["all", "kendall_tau"] == 1.0
    assert ra.loc["all", "tau_lo"] <= 1.0 <= ra.loc["all", "tau_hi"]
    tests = report.with_holm([{"p": 0.01}, {"p": 0.04}])
    assert tests["p_holm"].tolist() == [0.02, 0.04]


def test_paper_parity_and_2x2_from_saved_recs(tmp_path):
    """200-item catalog (recs need k = 100). User 0: item 1 x3 (organic, novel), item 2 x1
    (recommended, repeat); user 1: item 150 x1 (organic, novel). Everyone gets items 0..99."""
    t = make_targets([(0, 1, True, False), (0, 2, False, True), (1, 150, True, False)]) \
        .with_columns(pl.Series("n_events", [3, 1, 1], dtype=pl.Int32))
    split = Split(n_users=2, n_items=200, user_index={}, item_index={}, train=pl.DataFrame(),
                  train_listens_plus=pl.DataFrame(), targets=t, cutoff_ts=0, window_start=0,
                  window_end=1)
    recs = np.tile(np.arange(100), (2, 1))
    _write_run(tmp_path, "mostpop__all__test", [0, 1], {"all": [0.6, 0.0]}, recs=recs,
               n_items=200)
    par = report.paper_parity_table(tmp_path, split)
    # user 0: hits at ranks 2, 3 -> DCG 1/log2(3) + 1/2; IDCG over min(4 events, 10) = 4 hits
    ndcg0 = (1 / LOG2_3 + 0.5) / (1 + 1 / LOG2_3 + 0.5 + 1 / np.log2(5))
    assert par.loc["mostpop", ("ndcg@10", "parity")] == pytest.approx(ndcg0 / 2, abs=1e-4)
    assert par.loc["mostpop", ("ndcg@10", "distinct")] == pytest.approx(0.3)
    assert par.loc["mostpop", ("recall@10", "parity")] == pytest.approx(0.5 / 2)  # 2/4, 0/1
    assert par.loc["mostpop", ("ndcg@10", "delta")] == pytest.approx(ndcg0 / 2 - 0.0186, abs=1e-4)
    grid = report.slice_grid_2x2(evalio.load_results(tmp_path), n_boot=50, split=split)
    assert grid.loc[("mostpop", "all"), "organic_novel"].startswith(f"{(1 / LOG2_3) / 2:.4f}")
    assert grid.loc[("mostpop", "all"), "organic_repeat"] == ""   # no such targets
    _write_run(tmp_path, "mostpop__all__test", [0, 1], {"all": [0.6, 0.0]}, recs=recs,
               n_items=999)
    with pytest.raises(ValueError, match="another dataset"):
        report.paper_parity_table(tmp_path, split)
