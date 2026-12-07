"""Notebook tables from results/ (no model is refit; everything reads the runner's files).

    python -m src.experiments.report --results results/ [--split test] [--boot 1000]

Tables:
  main_table        Q1: our Listen+ benchmark next to the Yambda paper, with deltas
  organic_grid      Q2: model x train_filter rows, test-subset columns, NDCG@10 [95% CI]
  paper_parity      Q1: our numbers under the official metric (event multiplicity), from saved recs
  organic_grid      (above)
  slice_grid_2x2    Q2: NDCG@10 on organic/recommended x repeat/novel target cells
  imitation_index   Q2: NDCG@10(recommended) / NDCG@10(organic), and relative to MostPop
  rank_agreement    Q2: Kendall tau of the model ranking on organic vs recommended targets
  paired_tests      Q1-Q3: paired bootstrap tests for the key comparisons, Holm-adjusted
  ranker_vs_best_retriever  ranker vs its best single retriever on all/repeat/novel targets
  ranker_feature_ablation   ranker with feature groups removed vs the full ranker, paired
  representation   one row per item representation (co-listening, latent factors, ID
                   sequence, raw audio, Semantic IDs), NDCG@10 [CI] per subset + coverage

Tagged runs (runner --tag, e.g. ranker__all__test__fg-retrieval) are ablation arms: they are
left out of every (model, train_filter) table so they never overwrite the untagged run, and
are read through `index_tagged` by the tables built for them.
  cost_table        fit seconds, recommend ms/user, peak RSS
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from src.data.types import Split
from src.eval.metrics import bootstrap_ci, holm, paired_bootstrap
from src.experiments import evalio
from src.experiments.evalio import load_per_user, load_results

METRICS = ("ndcg@10", "ndcg@100", "recall@10", "recall@100", "coverage@10", "coverage@100")
SUBSETS = ("all", "organic", "recommended", "repeat", "novel", "tail")
SUBSETS_2X2 = ("organic_repeat", "organic_novel", "recommended_repeat", "recommended_novel")
# Near-duplicates would count one family's ordering several times in Kendall tau; keep one
# representative each (decaypop for popularity, sasrec for the SASRec family).
RANK_EXCLUDE = ("random", "mostpop", "sid_sasrec", "sid_only_sasrec")

# Yambda-50M Listen+, Table from arXiv 2505.22238 (Yambda-5B paper).
PAPER = pd.DataFrame.from_dict({
    "random":   (0.0000, 0.0000, 0.0000, 0.0002, 0.1363, 0.7692),
    "mostpop":  (0.0186, 0.0249, 0.0064, 0.0321, 0.0000, 0.0002),
    "decaypop": (0.0260, 0.0323, 0.0122, 0.0479, 0.0000, 0.0002),
    "itemknn":  (0.0781, 0.0934, 0.0373, 0.1297, 0.0180, 0.0874),
    "ials":     (0.0407, 0.0642, 0.0128, 0.0808, 0.0044, 0.0156),
    "bpr":      (0.0389, 0.0641, 0.0139, 0.0836, 0.0257, 0.0999),
    "sansa":    (0.0069, 0.0095, 0.0031, 0.0137, 0.0114, 0.0730),
    "sasrec":   (0.0748, 0.0764, 0.0325, 0.1026, 0.0130, 0.0310),
}, orient="index", columns=list(METRICS))


# ---------------------------------------------------------------- access helpers

def index_records(records: list[dict]) -> dict[tuple[str, str], dict]:
    """(model, train_filter) -> record, seed 0 and untagged only (seeds > 0 feed the
    seed-variance table; tagged ablation arms are in `index_tagged`)."""
    return {(r["model"], r["train_filter"]): r for r in records
            if r.get("seed", 0) == 0 and not r.get("tag")}


def index_tagged(records: list[dict]) -> dict[tuple[str, str, str], dict]:
    """(model, train_filter, tag) -> record for seed 0; untagged runs have tag ""."""
    return {(r["model"], r["train_filter"], r.get("tag") or ""): r for r in records
            if r.get("seed", 0) == 0}


@lru_cache(maxsize=512)
def _per_user(path: str) -> dict:
    return load_per_user(Path(path))


def per_user(rec: dict, subset: str, metric: str = "ndcg@10") -> tuple[np.ndarray, np.ndarray]:
    """(users, values) of one run on one subset."""
    d = _per_user(str(rec["per_user_path"])).get(subset, {})
    return d.get("users", np.zeros(0, np.int64)), d.get(metric, np.zeros(0))


def mean(rec: dict, subset: str, metric: str) -> float:
    return rec["subsets"].get(subset, {}).get("means", {}).get(metric, np.nan)


def joint_boot_means(arrays: list[np.ndarray], n: int, seed: int,
                     chunk: int = 100) -> np.ndarray:
    """[len(arrays), n] resampled means, ONE user resample shared by every array.

    The arrays must be aligned by user. Sharing the draw keeps the correlation between
    them (a user easy on organic targets is often easy on recommended ones), which an
    independent resample per array would throw away and so widen the CI of any ratio.
    """
    rng = np.random.default_rng(seed)
    size = len(arrays[0])
    out = np.empty((len(arrays), n))
    for s in range(0, n, chunk):
        idx = rng.integers(0, size, (min(chunk, n - s), size))
        for j, a in enumerate(arrays):
            out[j, s:s + len(idx)] = a[idx].mean(axis=1)
    return out


def _quantiles(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval over the finite resamples (a resample with a zero denominator
    gives inf, which says nothing about the interval)."""
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    lo, hi = np.quantile(x, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def ci_cell(values: np.ndarray, n: int, digits: int = 4) -> str:
    if len(values) == 0:
        return ""
    ci = bootstrap_ci(values, n=n)
    return f"{ci.mean:.{digits}f} [{ci.lo:.{digits}f}, {ci.hi:.{digits}f}]"


MODEL_ORDER = ["random", "mostpop", "decaypop", "history", "itemknn", "ials", "bpr", "sansa",
               "sasrec", "sid_sasrec", "sid_only_sasrec", "ranker"]


def model_rank(m: str) -> tuple[int, str]:
    """Paper order first, then ours (history, sid_sasrec, ranker)."""
    return (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m)


def order_models(models) -> list[str]:
    return sorted(set(models), key=model_rank)


def run_rank(key: tuple[str, str]) -> tuple:
    return (*model_rank(key[0]), filter_order(key[1]), key[1])


# ---------------------------------------------------------------- tables

def main_table(records: list[dict], train_filter: str = "all",
               metrics: tuple[str, ...] = METRICS) -> pd.DataFrame:
    """Q1: our numbers, the paper's, and ours - paper for every headline metric."""
    idx = index_records(records)
    models = order_models(m for m, f in idx if f == train_filter)
    cols = {}
    for metric in metrics:
        ours = pd.Series({m: mean(idx[(m, train_filter)], "all", metric) for m in models})
        paper = PAPER[metric].reindex(models)
        cols[(metric, "ours")] = ours
        cols[(metric, "paper")] = paper
        cols[(metric, "delta")] = ours - paper
        if metric.startswith("coverage@"):
            # The paper's Coverage implies a denominator near the train-seen catalog, not the
            # full 934K items; show that variant beside it so the comparison is fair.
            seen = metric.replace("coverage@", "coverage_seen@")
            cols[(seen, "ours")] = pd.Series(
                {m: mean(idx[(m, train_filter)], "all", seen) for m in models})
    return pd.DataFrame(cols).round(4)


def organic_grid(records: list[dict], metric: str = "ndcg@10", n_boot: int = 1000,
                 with_ci: bool = True) -> pd.DataFrame:
    """Q2: rows (model, train_filter), columns test subsets; cells mean [95% bootstrap CI]."""
    idx = index_records(records)
    rows = {}
    for (m, f) in sorted(idx, key=run_rank):
        rec = idx[(m, f)]
        rows[(m, f)] = {s: (ci_cell(per_user(rec, s, metric)[1], n_boot) if with_ci
                            else round(mean(rec, s, metric), 4))
                        for s in SUBSETS if s in rec["subsets"]}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.names = ["model", "train_filter"]
    return out


def filter_order(f: str) -> int:
    order = ["all", "organic", "recommended"]
    return order.index(f) if f in order else len(order)


def both_slices(rec: dict, metric: str = "ndcg@10"
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(users, organic values, recommended values) for users with targets in both slices."""
    uo, vo = per_user(rec, "organic", metric)
    ur, vr = per_user(rec, "recommended", metric)
    common, io, ir = np.intersect1d(uo, ur, return_indices=True)
    return common, vo[io], vr[ir]


def imitation_index(records: list[dict], metric: str = "ndcg@10", n_boot: int = 1000,
                    seed: int = 0, reference: str = "mostpop") -> pd.DataFrame:
    """NDCG@10 on recommended targets / NDCG@10 on organic targets, per run.

    Raw ratios are mostly a property of the slices (base rate, |T_u|, popularity of
    rec-driven targets): MostPop scores about as high as SASRec. So the table also divides
    by the reference model's index (MostPop, same train filter if run, else 'all').
    Both are computed on users with targets in BOTH slices, and every CI resamples those
    users once for all four means, so the paired structure is kept.
    """
    idx = index_records(records)
    rows = {}
    for (m, f), rec in idx.items():
        users, org_v, rec_v = both_slices(rec, metric)
        if len(users) == 0 or org_v.mean() == 0:
            continue
        ref = idx.get((reference, f), idx.get((reference, "all")))
        arrays = [org_v, rec_v]
        if ref is not None:
            ref_users, ref_org, ref_rec = both_slices(ref, metric)
            if not np.array_equal(ref_users, users):
                raise ValueError(f"{m}/{f} and {reference} were evaluated on different users")
            arrays += [ref_org, ref_rec]
        boot = joint_boot_means(arrays, n_boot, seed)
        with np.errstate(divide="ignore", invalid="ignore"):
            index_b = boot[1] / boot[0]
            rel_b = index_b / (boot[3] / boot[2]) if ref is not None else np.full(n_boot, np.nan)
            index = rec_v.mean() / org_v.mean()
            rel = index / (arrays[3].mean() / arrays[2].mean()) if ref is not None else np.nan
        rows[(m, f)] = {"n_users_both": len(users), f"{metric}_recommended": rec_v.mean(),
                        f"{metric}_organic": org_v.mean(), "imitation_index": index,
                        "lo": _quantiles(index_b)[0], "hi": _quantiles(index_b)[1],
                        f"relative_to_{reference}": rel, "rel_lo": _quantiles(rel_b)[0],
                        "rel_hi": _quantiles(rel_b)[1]}
    out = pd.DataFrame.from_dict(rows, orient="index").round(4)
    if len(out):
        out = out.loc[sorted(out.index, key=run_rank)]
        out.index.names = ["model", "train_filter"]
    return out


def _slice_matrix(idx: dict, models: list[str], f: str, subset: str,
                  metric: str) -> np.ndarray | None:
    """[models, users] per-user values on one subset; None if any run lacks the subset."""
    rows = [per_user(idx[(m, f)], subset, metric) for m in models]
    if any(len(u) == 0 for u, _ in rows):
        return None
    for m, (u, _) in zip(models, rows):
        if not np.array_equal(u, rows[0][0]):
            raise ValueError(f"{m}/{f} and {models[0]}/{f} differ in users on {subset}")
    return np.stack([v for _, v in rows])


def rank_agreement(records: list[dict], metric: str = "ndcg@10",
                   exclude: tuple[str, ...] = RANK_EXCLUDE, n_boot: int = 1000,
                   seed: int = 0) -> pd.DataFrame:
    """Kendall tau between model orderings on organic vs recommended targets, per train filter.

    tau near 1: the subsets agree on which model is best, so offline leaderboards built on
    mixed logs are safe. Low tau: the leaderboard depends on which kind of event you score.
    One model per family (RANK_EXCLUDE), and the CI resamples users within each slice
    (one draw shared by all models), since scipy's p-value treats models as independent.
    """
    idx = index_records(records)
    rows = {}
    for f in sorted({f for _, f in idx}, key=filter_order):
        models = [m for m in order_models(m for m, ff in idx if ff == f) if m not in exclude]
        if len(models) < 3:
            continue
        org_m = _slice_matrix(idx, models, f, "organic", metric)
        rec_m = _slice_matrix(idx, models, f, "recommended", metric)
        if org_m is None or rec_m is None:
            continue
        org, rec = org_m.mean(axis=1), rec_m.mean(axis=1)
        tau, p = kendalltau(org, rec)
        bo = joint_boot_means(list(org_m), n_boot, seed)
        br = joint_boot_means(list(rec_m), n_boot, seed + 1)
        taus = np.array([kendalltau(bo[:, b], br[:, b])[0] for b in range(n_boot)])
        lo, hi = _quantiles(taus)
        rows[f] = {"n_models": len(models), "kendall_tau": round(tau, 3),
                   "tau_lo": round(lo, 3), "tau_hi": round(hi, 3), "p": round(p, 4),
                   "order_organic": " > ".join(np.array(models)[np.argsort(org)[::-1]]),
                   "order_recommended": " > ".join(np.array(models)[np.argsort(rec)[::-1]])}
    return pd.DataFrame.from_dict(rows, orient="index")


def slice_grid_2x2(records: list[dict], metric: str = "ndcg@10", n_boot: int = 1000,
                   split: Split | None = None) -> pd.DataFrame:
    """NDCG@10 [95% CI] on organic/recommended x repeat/novel cells.

    Organic targets are mostly repeats and recommended ones mostly novel, so the organic vs
    recommended gap mixes source with repeat-vs-novel; within a repeat (or novel) column the
    source effect is read on its own. Rows: train filters all, organic and any random-matched
    control. Cells missing from a record are recomputed from its saved recs if `split` is
    given (no refit), otherwise left blank.
    """
    idx = index_records(records)
    keep = [k for k in sorted(idx, key=run_rank)
            if k[1] in ("all", "organic") or k[1].startswith("random")]
    rows = {}
    for key in keep:
        rec = idx[key]
        rows[key] = {s: ci_cell(_subset_values(rec, s, metric, split), n_boot)
                     for s in SUBSETS_2X2}
    out = pd.DataFrame.from_dict(rows, orient="index", columns=list(SUBSETS_2X2))
    if len(out):
        out.index.names = ["model", "train_filter"]
    return out


def _subset_values(rec: dict, subset: str, metric: str, split: Split | None) -> np.ndarray:
    """Per-user values from the run's saved arrays, else re-scored from its saved recs."""
    values = per_user(rec, subset, metric)[1]
    if len(values) or split is None or "recs_path" not in rec \
            or not Path(rec["recs_path"]).exists():
        return values
    z = np.load(rec["recs_path"])
    res = evalio.evaluate(z["recs"], z["users"], split.targets, split.n_items, subset=subset)
    return np.zeros(0) if res is None else res.per_user[metric]


def paired(rec_a: dict, rec_b: dict, subset: str, metric: str, n_boot: int) -> dict | None:
    """Paired bootstrap of two runs on one subset; None if the subset was not scored.

    Raises when the user sets differ (as metrics.compare does): in a correct sweep they are
    identical, so a mismatch means runs from different splits or datasets got mixed.
    """
    ua, va = per_user(rec_a, subset, metric)
    ub, vb = per_user(rec_b, subset, metric)
    if not np.array_equal(ua, ub):
        name = lambda r: r.get("stem", f"{r['model']}/{r['train_filter']}")  # noqa: E731
        raise ValueError(f"{name(rec_a)} and {name(rec_b)} were evaluated on different users "
                         f"on {subset!r} ({len(ua)} vs {len(ub)}); were they run on one split?")
    if len(ua) == 0:
        return None
    t = paired_bootstrap(va, vb, n=n_boot)
    return {"subset": subset, "metric": metric, "n_users": len(ua),
            "mean_a": va.mean(), "mean_b": vb.mean(),
            "diff": t.diff, "lo": t.lo, "hi": t.hi, "p": t.p}


def with_holm(rows: list[dict]) -> pd.DataFrame:
    """Rows of paired tests as a table with a Holm-adjusted p over the whole family."""
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].to_numpy())
    return out.round({"mean_a": 4, "mean_b": 4, "diff": 4, "lo": 4, "hi": 4, "p": 4,
                      "p_holm": 4})


def key_comparisons(idx: dict) -> list[tuple[str, tuple, tuple, str]]:
    """(label, run a, run b, subset) for the study's pre-registered comparisons."""
    out = [("sasrec vs itemknn", ("sasrec", "all"), ("itemknn", "all"), "all"),
           ("sid_sasrec vs sasrec", ("sid_sasrec", "all"), ("sasrec", "all"), "novel"),
           ("sid_sasrec vs sasrec", ("sid_sasrec", "all"), ("sasrec", "all"), "tail"),
           ("sid_sasrec vs sasrec", ("sid_sasrec", "all"), ("sasrec", "all"), "organic"),
           ("sid_only_sasrec vs sasrec", ("sid_only_sasrec", "all"), ("sasrec", "all"), "novel"),
           ("sid_only_sasrec vs sasrec", ("sid_only_sasrec", "all"), ("sasrec", "all"), "tail"),
           ("ranker vs history", ("ranker", "all"), ("history", "all"), "repeat"),
           ("ranker vs sasrec", ("ranker", "all"), ("sasrec", "all"), "novel")]
    for m in order_models(m for m, _ in idx):
        out.append((f"{m}: organic-trained vs all-trained", (m, "organic"), (m, "all"),
                    "organic"))
    return [c for c in out if c[1] in idx and c[2] in idx]


def paired_tests(records: list[dict], metric: str = "ndcg@10", n_boot: int = 1000) -> pd.DataFrame:
    idx = index_records(records)
    rows = []
    for label, a, b, subset in key_comparisons(idx):
        r = paired(idx[a], idx[b], subset, metric, n_boot)
        if r is not None:
            rows.append({"comparison": label, **r})
    return with_holm(rows)


def seed_table(records: list[dict], metric: str = "ndcg@10") -> pd.DataFrame:
    """Mean and std of a metric across seeds, for runs with more than one seed."""
    df = pd.DataFrame([{"model": r["model"], "train_filter": r["train_filter"],
                        "seed": r.get("seed", 0), metric: mean(r, "all", metric)}
                       for r in records if not r.get("tag")])
    if df.empty:
        return df
    g = df.groupby(["model", "train_filter"])[metric].agg(["count", "mean", "std"])
    return g[g["count"] > 1].round(4)


def ranker_vs_retrievers(records: list[dict], subsets: tuple[str, ...] = ("all", "repeat", "novel"),
                         metric: str = "ndcg@10", n_boot: int = 1000) -> pd.DataFrame:
    """Ranker vs its strongest single retriever, chosen per subset and train filter.

    Picking the best retriever separately on each subset is the conservative baseline:
    UserHistory is hard to beat on repeat targets and SASRec/ItemKNN on novel ones, so the
    ranker only "wins" a subset if it beats the specialist for that subset.
    """
    idx = index_records(records)
    rows = []
    for (m, f), rec in sorted(idx.items(), key=lambda kv: run_rank(kv[0])):
        if m != "ranker":
            continue
        names = rec.get("model_report", {}).get("retrievers", [])
        for subset in subsets:
            pool = [(mean(idx[(r, f)], subset, metric), r) for r in names if (r, f) in idx]
            if not pool:
                continue
            best = max(pool)[1]
            t = paired(rec, idx[(best, f)], subset, metric, n_boot)
            if t is not None:
                rows.append({"train_filter": f, "best_retriever": best, **t})
    return with_holm(rows)


def cost_table(records: list[dict]) -> pd.DataFrame:
    idx = index_records(records)
    rows = {k: {"fit_s": r["fit_s"], "recommend_ms_per_user": r["recommend_ms_per_user"],
                "peak_rss_mb": r["peak_rss_mb"], "n_eval_users": r["n_eval_users"]}
            for k, r in idx.items() if k[1] == "all"}
    out = pd.DataFrame.from_dict(rows, orient="index")
    if len(out):
        out.index = [m for m, _ in out.index]
        out = out.loc[order_models(out.index)]
    return out


def popularity_bias(records: list[dict], k: int = 10) -> pd.DataFrame:
    """Mean log(1 + train popularity) of recommended items and Gini of exposure, filter=all."""
    idx = index_records(records)
    models = order_models(m for m, f in idx if f == "all")
    return pd.DataFrame({m: {f"logpop@{k}": mean(idx[(m, "all")], "all", f"logpop@{k}"),
                             f"gini@{k}": mean(idx[(m, "all")], "all", f"gini@{k}")}
                         for m in models}).T.round(4)


def ranker_importance(records: list[dict]) -> pd.DataFrame:
    """LambdaRank gain importance, normalized to sum to 1, one column per train filter
    (tagged runs as '<filter>/<tag>'; a feature a run did not use is blank)."""
    cols = {"/".join(filter(None, (r["train_filter"], r.get("tag")))):
            r["model_report"]["feature_importance_gain"]
            for r in records if r["model"] == "ranker" and "model_report" in r
            and r.get("seed", 0) == 0}
    out = pd.DataFrame(cols)
    if len(out):
        out = (out / out.sum()).round(4).sort_values(out.columns[0], ascending=False)
    return out


ABLATION_PREFIX = "fg-"   # runner tags of ranker feature-group arms, e.g. fg-retrieval-habit


def ablation_arms(records: list[dict], train_filter: str) -> list[tuple[tuple[str, ...], dict]]:
    """(feature groups, record) for the untagged full ranker and every fg-* arm, fewest
    groups first. A record written before feature groups existed used every group."""
    from src.models.ranker import ALL_GROUPS
    arms = []
    for (m, f, tag), rec in index_tagged(records).items():
        if m == "ranker" and f == train_filter and (tag == "" or tag.startswith(ABLATION_PREFIX)):
            groups = (rec.get("model_report") or {}).get("feature_groups", ALL_GROUPS)
            arms.append((tuple(groups), rec))
    return sorted(arms, key=lambda a: (len(a[0]), a[1].get("tag") or ""))


def ranker_feature_ablation(records: list[dict], n_boot: int = 1000, train_filter: str = "all",
                            subsets: tuple[str, ...] = ("all", "repeat", "novel"),
                            metric: str = "ndcg@10") -> pd.DataFrame:
    """NDCG@10 of each feature-group set, and reduced set - full ranker, paired over users.

    Why an ablation: gain importance credits whichever correlated feature the trees split on
    first, so it cannot say whether the ranker would lose anything without a group. Holm
    adjusts over every (arm, subset) test in the table.
    """
    arms = ablation_arms(records, train_filter)
    full = index_tagged(records).get(("ranker", train_filter, ""))
    if full is None or len(arms) < 2:
        return pd.DataFrame()
    rows, tests = {}, []
    for groups, rec in arms:
        label = "+".join(groups) + (" (full)" if rec is full else "")
        label = label if label not in rows else f"{label} [{rec.get('tag')}]"
        rows[label] = {(s, metric): round(mean(rec, s, metric), 4) for s in subsets}
        rows[label][("", "tag")] = rec.get("tag") or ""
        for s in subsets:
            t = paired(rec, full, s, metric, n_boot) if rec is not full else None
            if t is not None:
                tests.append({"label": label, "subset": s, **t})
    holm_p = with_holm(tests)
    for t in holm_p.to_dict("records"):
        rows[t["label"]][(t["subset"], "diff [CI]")] = f"{t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]"
        rows[t["label"]][(t["subset"], "p_holm")] = t["p_holm"]
    cols = [("", "tag")] + [(s, c) for s in subsets for c in (metric, "diff [CI]", "p_holm")]
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=cols)
    out.index.name = "feature_groups"
    return out


# (label, model): one model per item representation, all on the same Listen+ task.
REPRESENTATIONS = (
    ("co-listening vector", "itemknn"),
    ("latent factors (iALS)", "ials"),
    ("latent factors (BPR)", "bpr"),
    ("learned ID embedding sequence", "sasrec"),
    ("raw audio embedding", "audioknn"),
    ("Semantic ID only", "sid_only_sasrec"),
    ("Semantic ID + ID", "sid_sasrec"),
)


def representation_table(records: list[dict], n_boot: int = 1000, train_filter: str = "all",
                         subsets: tuple[str, ...] = ("all", "repeat", "novel", "tail"),
                         metric: str = "ndcg@10") -> pd.DataFrame:
    """Which item representation works best on the same task: NDCG@10 [95% CI] per test
    subset and coverage@100, one row per representation whose run exists."""
    idx = index_records(records)
    rows = {}
    for label, model in REPRESENTATIONS:
        rec = idx.get((model, train_filter))
        if rec is None:
            continue
        rows[label] = {"model": model,
                       **{s: ci_cell(per_user(rec, s, metric)[1], n_boot) for s in subsets},
                       "coverage@100": round(mean(rec, "all", "coverage@100"), 4)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    if len(out):
        out.index.name = "representation"
    return out


PARITY_METRICS = ("ndcg@10", "ndcg@100", "recall@10", "recall@100")


def paper_parity_table(results_dir: str | Path, split: Split, split_key: str | None = None,
                       train_filter: str = "all") -> pd.DataFrame:
    """Q1 under the paper's metric: saved recs re-scored with event multiplicity, no refit.

    The official Yambda evaluator counts every window Listen+ event, so |T_u| (IDCG ideal
    hits, Recall denominator) is the sum of n_events; hits stay binary. The paper's numbers
    used Recall = hits / num_positives ("parity"); the current official code divides by
    min(num_positives, k) ("official_min_k"). "distinct" is our default (one per item).
    """
    key = split_key or split.meta.get("split_key")
    idx = index_records(load_results(results_dir, split.mode, key))
    rows = {}
    for m in order_models(m for m, f in idx if f == train_filter):
        rec = idx[(m, train_filter)]
        if rec.get("n_items", split.n_items) != split.n_items:
            raise ValueError(f"{rec['stem']} has n_items={rec['n_items']}, split has "
                             f"{split.n_items}: the record comes from another dataset")
        z = np.load(rec["recs_path"])
        par = evalio.evaluate(z["recs"], z["users"], split.targets, split.n_items,
                              multiplicity=True)
        off = evalio.evaluate(z["recs"], z["users"], split.targets, split.n_items,
                              multiplicity=True, recall_denominator="min_k")
        row = {}
        for metric in PARITY_METRICS:
            paper = PAPER.loc[m, metric] if m in PAPER.index else np.nan
            row[(metric, "distinct")] = mean(rec, "all", metric)
            row[(metric, "parity")] = par.means[metric]
            row[(metric, "paper")] = paper
            row[(metric, "delta")] = par.means[metric] - paper
            if metric.startswith("recall@"):
                row[(metric, "official_min_k")] = off.means[metric]
        rows[m] = row
    return pd.DataFrame.from_dict(rows, orient="index").round(4)


def build_all(results_dir: str | Path, split: str = "test", n_boot: int = 1000,
              split_key: str | None = None, eval_split: Split | None = None
              ) -> dict[str, pd.DataFrame]:
    """Every table. `split_key` drops records from another split (see load_results);
    `eval_split` (the loaded Split) adds paper_parity and fills 2x2 cells from saved recs."""
    records = load_results(results_dir, split, split_key)
    parity = ({"paper_parity": paper_parity_table(results_dir, eval_split, split_key)}
              if eval_split is not None else {})
    return {"main_benchmark": main_table(records), **parity,
            "organic_grid_ndcg10": organic_grid(records, n_boot=n_boot),
            "slice_grid_2x2": slice_grid_2x2(records, n_boot=n_boot, split=eval_split),
            "imitation_index": imitation_index(records, n_boot=n_boot),
            "rank_agreement": rank_agreement(records, n_boot=n_boot),
            "paired_tests": paired_tests(records, n_boot=n_boot),
            "ranker_vs_best_retriever": ranker_vs_retrievers(records, n_boot=n_boot),
            "popularity_bias": popularity_bias(records),
            "seed_variance": seed_table(records),
            "cost": cost_table(records),
            "ranker_importance": ranker_importance(records),
            "ranker_feature_ablation": ranker_feature_ablation(records, n_boot=n_boot),
            "representation": representation_table(records, n_boot=n_boot)}


def to_markdown(tables: dict[str, pd.DataFrame]) -> str:
    parts = []
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df = df.copy()
            df.columns = [" ".join(c) for c in df.columns]
        parts.append(f"### {name}\n\n{df.to_markdown()}\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--split-key", default=None,
                    help="keep only records with this split_key (drops stale/synthetic runs)")
    ap.add_argument("--out", default=None, help="write markdown here as well as stdout")
    a = ap.parse_args(argv)
    md = to_markdown(build_all(a.results, a.split, a.boot, a.split_key))
    print(md)
    if a.out:
        Path(a.out).write_text(md)


if __name__ == "__main__":
    main()
