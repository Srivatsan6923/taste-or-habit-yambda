"""Validity checks shown in the notebook before any model comparison.

Each check returns a Check row instead of raising, so the notebook can print one table of
pass/fail results. Call `.require()` on a Check to turn a failure into an exception.
"""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd
import polars as pl

from src.eval.metrics import EvalResult, evaluate, select_targets, validate_recs


class Check(NamedTuple):
    name: str
    passed: bool
    detail: str

    def require(self) -> "Check":
        if not self.passed:
            raise AssertionError(f"sanity check failed: {self.name}: {self.detail}")
        return self


def report(checks: Sequence[Check]) -> pd.DataFrame:
    """One table of all checks for the notebook."""
    return pd.DataFrame(checks, columns=Check._fields)


def oracle_recs(users: np.ndarray, targets: pl.DataFrame, n_items: int, k: int,
                target_type: str = "listen_plus") -> np.ndarray:
    """Each user's targets first, then the lowest-index non-target items as padding."""
    t = select_targets(targets, target_type).group_by("u").agg(pl.col("i").unique().sort())
    by_user = dict(zip(t.get_column("u").to_list(), t.get_column("i").to_list()))
    out = np.empty((len(users), k), dtype=np.int64)
    for r, u in enumerate(users):  # a fixture, not a hot path: clarity beats vectorization
        rel = by_user.get(int(u), [])[:k]
        rel_set = set(rel)
        out[r] = rel + [i for i in range(k + len(rel)) if i not in rel_set][:k - len(rel)]
    return out


def random_recs(n_users: int, n_items: int, k: int, seed: int = 0) -> np.ndarray:
    """k distinct uniformly random items per user."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(n_items, size=k, replace=False) for _ in range(n_users)])


def check_recs(recs: np.ndarray, n_items: int, k: int | None = None) -> Check:
    """Integer indices in [0, n_items), no duplicate items within a row's top k."""
    try:
        validate_recs(np.asarray(recs), n_items, k or np.asarray(recs).shape[-1])
        return Check("recs valid", True, f"shape {np.shape(recs)}, all in [0, {n_items})")
    except ValueError as e:
        return Check("recs valid", False, str(e))


def check_oracle(users: np.ndarray, targets: pl.DataFrame, n_items: int, k: int = 10,
                 target_type: str = "listen_plus") -> Check:
    """Perfect recs must give NDCG@k = 1 for everyone and Recall@k = 1 when |T_u| <= k."""
    r = evaluate(oracle_recs(users, targets, n_items, k, target_type), users, targets,
                 n_items, ks=(k,), target_type=target_type)
    t = select_targets(targets, target_type).unique(["u", "i"])
    uu, n_rel = np.unique(t.get_column("u").to_numpy(), return_counts=True)
    small = n_rel[np.searchsorted(uu, r.users)] <= k
    ndcg, rec = r.per_user[f"ndcg@{k}"], r.per_user[f"recall@{k}"]
    ok = np.allclose(ndcg, 1.0) and np.allclose(rec[small], 1.0)
    return Check(f"oracle NDCG@{k}=Recall@{k}=1", bool(ok),
                 f"min NDCG {ndcg.min():.4f}, min Recall (|T_u|<=k, {small.sum()} users) "
                 f"{rec[small].min(initial=1.0):.4f}")


def check_random(users: np.ndarray, targets: pl.DataFrame, n_items: int, k: int = 10,
                 target_type: str = "listen_plus", seed: int = 0) -> Check:
    """Uniform random recs must score Recall@k close to its expectation k / n_items."""
    r = evaluate(random_recs(len(users), n_items, k, seed), users, targets, n_items,
                 ks=(k,), target_type=target_type)
    rec = r.per_user[f"recall@{k}"]
    expected = k / n_items
    tol = 4 * rec.std() / np.sqrt(len(rec)) + 1e-3  # 4 standard errors, floor for tiny n
    return Check(f"random Recall@{k} ~ k/|I|", bool(abs(rec.mean() - expected) <= tol),
                 f"observed {rec.mean():.5f}, expected {expected:.5f}, "
                 f"NDCG@{k} {r.means[f'ndcg@{k}']:.5f}")


def check_same_users(results: Sequence[EvalResult]) -> Check:
    """Comparisons are only valid when every model was scored on the same user set."""
    ref = results[0]
    bad = [r.label for r in results[1:] if not np.array_equal(r.users, ref.users)]
    detail = (f"{len(results)} runs on {len(ref.users)} users" if not bad
              else f"differ from {ref.label}: {', '.join(bad)}")
    return Check("same evaluated users", not bad, detail)
