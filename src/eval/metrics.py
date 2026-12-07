"""Full-catalog top-k evaluation for the Yambda Listen+ benchmark.

Every metric is computed per user first. The headline number is the mean over evaluated
users, and the per-user arrays feed bootstrap CIs and paired tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple, Sequence

import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp

# Target subsets. A user enters a subset's evaluation only with >= 1 target in it.
# The 2x2 cells exist because organic targets are mostly repeats and recommended ones mostly
# novel: comparing organic with recommended alone re-measures repeat vs novel.
SUBSETS: dict[str, pl.Expr] = {
    "organic": pl.col("is_organic"),
    "recommended": ~pl.col("is_organic"),
    "repeat": pl.col("is_repeat"),
    "novel": ~pl.col("is_repeat"),
    "organic_repeat": pl.col("is_organic") & pl.col("is_repeat"),
    "organic_novel": pl.col("is_organic") & ~pl.col("is_repeat"),
    "recommended_repeat": ~pl.col("is_organic") & pl.col("is_repeat"),
    "recommended_novel": ~pl.col("is_organic") & ~pl.col("is_repeat"),
}
Subset = str | Callable[[pl.DataFrame], pl.DataFrame] | None
DEFAULT_METRICS = ("ndcg@10", "ndcg@100", "recall@10", "recall@100", "coverage@10", "coverage@100")


@dataclass
class EvalResult:
    """Per-user metric arrays (aligned with `users`) plus their means and run metadata.

    Catalog-level metrics (coverage@k, gini@k) have no per-user value; they live only in
    `means`.
    """
    per_user: dict[str, np.ndarray]
    users: np.ndarray
    means: dict[str, float]
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Row label for tables and plots, e.g. 'itemknn/organic'."""
        parts = [self.meta.get("model"), self.meta.get("train_filter")]
        return "/".join(str(p) for p in parts if p) or "unnamed"

    def to_json(self, path: str | Path | None = None) -> str:
        """Serialize (and optionally write) as results/<model>__<filter>__<split>.json."""
        text = json.dumps({
            "users": self.users.tolist(), "means": self.means, "meta": self.meta,
            "per_user": {k: v.tolist() for k, v in self.per_user.items()}})
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text)
        return text

    @classmethod
    def from_json(cls, src: str | Path) -> "EvalResult":
        """Load from a JSON string or a file path."""
        text = str(src) if str(src).lstrip().startswith("{") else Path(src).read_text()
        d = json.loads(text)
        return cls(per_user={k: np.asarray(v, dtype=float) for k, v in d["per_user"].items()},
                   users=np.asarray(d["users"], dtype=np.int64), means=d["means"], meta=d["meta"])


def validate_recs(recs: np.ndarray, n_items: int, k: int) -> None:
    """Raise on recs that would silently inflate metrics (duplicates count as extra hits)."""
    if recs.ndim != 2 or recs.shape[1] < k:
        raise ValueError(f"recs must be [n_users, >= {k}], got shape {recs.shape}")
    if not np.issubdtype(recs.dtype, np.integer):
        raise ValueError(f"recs must be integer item indices, got {recs.dtype}")
    if recs.size and (recs.min() < 0 or recs.max() >= n_items):
        raise ValueError(f"recs contain item indices outside [0, {n_items})")
    s = np.sort(recs[:, :k], axis=1)
    n_dup = int((s[:, 1:] == s[:, :-1]).any(axis=1).sum())
    if n_dup:
        raise ValueError(f"{n_dup} rows of recs contain duplicate items in the top {k}")


def select_targets(targets: pl.DataFrame, target_type: str = "listen_plus",
                   subset: Subset = None) -> pl.DataFrame:
    """Targets of one type, optionally restricted to a subset (name or callable)."""
    t = targets.filter(pl.col("target_type") == target_type)
    if subset is None:
        return t
    if callable(subset):
        return subset(t)
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; use one of {list(SUBSETS)} or a callable")
    return t.filter(SUBSETS[subset])


def _target_matrix(users: np.ndarray, t: pl.DataFrame, n_items: int,
                   multiplicity: bool = False) -> sp.csr_array:
    """CSR count matrix [len(users), n_items]; row r holds the targets of users[r].

    Each stored value is how many relevant copies the (u, i) cell is worth: 1 per target row,
    or the row's n_events window events with multiplicity. Lookups treat any value > 0 as
    one hit, so only the |T_u| row sums change.
    """
    tu = t.get_column("u").to_numpy().astype(np.int64)
    ti = t.get_column("i").to_numpy().astype(np.int64)
    if multiplicity:
        if "n_events" not in t.columns:
            raise ValueError("multiplicity=True needs targets with n_events; rebuild the "
                             "split with src.data.split.global_temporal_split")
        w = t.get_column("n_events").to_numpy().astype(np.int64)
    else:
        w = np.ones(len(tu), dtype=np.int64)
    row_of = np.full(max(users.max(), tu.max(initial=0)) + 1, -1, dtype=np.int64)
    row_of[users] = np.arange(len(users))
    rows = row_of[tu]
    keep = rows >= 0
    T = sp.csr_array((w[keep], (rows[keep], ti[keep])), shape=(len(users), n_items))
    T.sum_duplicates()
    if not multiplicity:
        T.data[:] = 1  # a repeated (u, i) row still counts as one relevant item
    return T


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of non-negative counts: 0 = uniform exposure, 1 = one item gets all."""
    x = np.sort(np.asarray(counts, dtype=float))
    n, total = len(x), x.sum()
    if total == 0:
        return 0.0
    return float(((2 * np.arange(1, n + 1) - n - 1) * x).sum() / (n * total))


def evaluate(recs: np.ndarray, users: np.ndarray, targets: pl.DataFrame, n_items: int,
             ks: Sequence[int] = (10, 100), target_type: str = "listen_plus",
             subset: Subset = None, recall_denominator: str = "all",
             item_pop: np.ndarray | None = None, meta: dict | None = None,
             multiplicity: bool = False) -> EvalResult:
    """Score top-k recs (row r is for users[r]) against full-catalog binary targets.

    multiplicity=True reproduces the official Yambda evaluator: |T_u| (ideal hits in IDCG and
    the Recall denominator) counts every qualifying window event (targets["n_events"]), so a
    track replayed 3 times that day is worth 3; a recommended item still scores one binary hit.
    Users with no target of this type/subset are skipped; users with targets but no recs row
    are counted in meta["n_target_users_without_recs"] (should be 0). `item_pop` (train counts
    per item) turns on the popularity-bias metrics logpop@k and gini@k.
    """
    recs, users = np.asarray(recs), np.asarray(users, dtype=np.int64)
    K = max(ks)
    if len(recs) != len(users) or len(np.unique(users)) != len(users):
        raise ValueError("users must be unique and aligned with the rows of recs")
    if recall_denominator not in ("all", "min_k"):
        raise ValueError("recall_denominator must be 'all' or 'min_k'")
    validate_recs(recs, n_items, K)

    t = select_targets(targets, target_type, subset)
    t_users = t.get_column("u").unique().to_numpy()
    has = np.isin(users, t_users)
    if not has.any():
        raise ValueError("no user in `users` has a target in this subset")
    users_e, recs_e = users[has], recs[has, :K]
    T = _target_matrix(users_e, t, n_items, multiplicity)
    n_rel = np.asarray(T.sum(axis=1)).astype(np.int64)  # |T_u|, events or distinct items
    m = len(users_e)
    hits = (T[np.repeat(np.arange(m), K), recs_e.ravel()].reshape(m, K) > 0).astype(float)

    discount = 1.0 / np.log2(np.arange(2, K + 2))
    ideal_dcg = np.cumsum(discount)  # ideal_dcg[j-1] = DCG of j hits at the top
    per_user: dict[str, np.ndarray] = {}
    means: dict[str, float] = {}
    for k in ks:
        n_hits = hits[:, :k].sum(axis=1)
        denom = n_rel if recall_denominator == "all" else np.minimum(n_rel, k)
        per_user[f"ndcg@{k}"] = (hits[:, :k] * discount[:k]).sum(axis=1) / ideal_dcg[np.minimum(n_rel, k) - 1]
        per_user[f"recall@{k}"] = n_hits / denom
        means[f"coverage@{k}"] = np.unique(recs_e[:, :k]).size / n_items
        if item_pop is not None:
            # The paper's Coverage values imply a denominator well below the full catalog,
            # likely the items seen in training; report that variant too so tables compare.
            seen = np.asarray(item_pop) > 0
            means[f"coverage_seen@{k}"] = seen[np.unique(recs_e[:, :k])].sum() / max(seen.sum(), 1)
            per_user[f"logpop@{k}"] = np.log1p(np.asarray(item_pop, dtype=float)[recs_e[:, :k]]).mean(axis=1)
            means[f"gini@{k}"] = gini(np.bincount(recs_e[:, :k].ravel(), minlength=n_items))
    means = {**{name: float(v.mean()) for name, v in per_user.items()}, **means}

    subset_name = subset if subset is None or isinstance(subset, str) else getattr(subset, "__name__", "custom")
    info = {"target_type": target_type, "subset": subset_name, "ks": list(ks),
            "recall_denominator": recall_denominator, "multiplicity": multiplicity,
            "n_users": m, "n_items": n_items,
            "n_targets": int(n_rel.sum()),
            "n_target_users_without_recs": int(len(t_users) - m)}
    return EvalResult(per_user=per_user, users=users_e, means=means, meta={**info, **(meta or {})})


class CI(NamedTuple):
    mean: float
    lo: float
    hi: float


class PairedTest(NamedTuple):
    diff: float  # mean(a - b)
    lo: float
    hi: float
    p: float     # two-sided bootstrap p-value for H0: mean(a - b) = 0


def _bootstrap_means(x: np.ndarray, n: int, seed: int, chunk: int = 100) -> np.ndarray:
    """Means of n user-level resamples; chunked so 1000 x 10K indices never sit in RAM."""
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for s in range(0, n, chunk):
        idx = rng.integers(0, len(x), size=(min(chunk, n - s), len(x)))
        out[s:s + len(idx)] = x[idx].mean(axis=1)
    return out


def bootstrap_ci(per_user: np.ndarray, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> CI:
    """Percentile CI of the mean, resampling users (the unit the metric averages over)."""
    x = np.asarray(per_user, dtype=float)
    boot = _bootstrap_means(x, n, seed)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return CI(float(x.mean()), float(lo), float(hi))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0,
                     alpha: float = 0.05) -> PairedTest:
    """Paired test on per-user differences; a[j] and b[j] must be the same user.

    Pairing removes between-user variance (some users are easy for every model), so it
    detects much smaller gaps than comparing two independent CIs. The p-value uses the
    bootstrap distribution shifted to mean 0 (Efron and Tibshirani, ch. 16).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays differ in shape: {a.shape} vs {b.shape}")
    d = a - b
    boot = _bootstrap_means(d, n, seed)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    extreme = np.abs(boot - d.mean()) >= abs(d.mean())
    return PairedTest(float(d.mean()), float(lo), float(hi), float((extreme.sum() + 1) / (n + 1)))


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control, no independence needed).

    Sorted ascending, p_(j) is multiplied by (m - j + 1) and the running maximum keeps the
    adjusted values monotone. NaN p-values are left NaN and do not count toward m.
    """
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    m = len(order)
    adj = np.minimum(1.0, np.maximum.accumulate(p[ok][order] * (m - np.arange(m))))
    vals = np.empty(m)
    vals[order] = adj
    out[ok] = vals
    return out


def compare(a: EvalResult, b: EvalResult, metric: str = "ndcg@10", **kw) -> PairedTest:
    """Paired bootstrap of a vs b on one metric, after checking both scored the same users."""
    if not np.array_equal(a.users, b.users):
        raise ValueError(f"{a.label} and {b.label} were evaluated on different users")
    return paired_bootstrap(a.per_user[metric], b.per_user[metric], **kw)


def _cell(r: EvalResult, metric: str, n: int, seed: int, digits: int) -> str:
    """'mean [lo, hi]' for per-user metrics, plain mean for catalog-level ones."""
    if metric not in r.per_user:
        return f"{r.means[metric]:.{digits}f}" if metric in r.means else ""
    ci = bootstrap_ci(r.per_user[metric], n=n, seed=seed)
    return f"{ci.mean:.{digits}f} [{ci.lo:.{digits}f}, {ci.hi:.{digits}f}]"


def results_table(results: Sequence[EvalResult], metrics: Sequence[str] = DEFAULT_METRICS,
                  n: int = 1000, seed: int = 0, digits: int = 4) -> pd.DataFrame:
    """One row per run, one column per metric, cells formatted 'mean [lo, hi]'."""
    rows = {r.label: {m: _cell(r, m, n, seed, digits) for m in metrics} for r in results}
    return pd.DataFrame.from_dict(rows, orient="index")


def slice_table(results_by_subset: dict[str, Sequence[EvalResult]], metric: str = "ndcg@10",
                n: int = 1000, seed: int = 0, digits: int = 4) -> pd.DataFrame:
    """Model x subset grid for one metric, e.g. {"all": [...], "organic": [...]} -> rows=models."""
    cols = {sub: {r.label: _cell(r, metric, n, seed, digits) for r in rs}
            for sub, rs in results_by_subset.items()}
    return pd.DataFrame(cols)
