"""Thin glue between the runner and src.eval.metrics: evaluation calls and result files.

Why a separate module: run.py and report.py must agree on one on-disk format, and keeping the
eval-area calls in one place means an interface change there is fixed in one file here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.eval import metrics as M

KS = (10, 100)


def evaluate(recs: np.ndarray, users: np.ndarray, targets: pl.DataFrame, n_items: int,
             subset=None, item_pop: np.ndarray | None = None, multiplicity: bool = False,
             recall_denominator: str = "all") -> M.EvalResult | None:
    """EvalResult for one subset, or None when no evaluated user has a target in it.

    `subset` takes any name in M.SUBSETS (including the 2x2 cells such as "organic_novel")
    or a callable; multiplicity / recall_denominator select the paper-parity variants.
    """
    try:
        return M.evaluate(recs, users, targets, n_items, ks=KS, target_type="listen_plus",
                          subset=subset, item_pop=item_pop, multiplicity=multiplicity,
                          recall_denominator=recall_denominator)
    except ValueError as e:
        if "no user" in str(e):
            return None
        raise


def payload(res: M.EvalResult | None) -> dict:
    """JSON-safe means + meta (per-user arrays go to the npz, keeping the JSON readable)."""
    if res is None:
        return {"means": {}, "meta": {"n_users": 0}}
    return {"means": res.means, "meta": res.meta}


def per_user(res: M.EvalResult | None) -> dict[str, np.ndarray]:
    if res is None:
        return {"users": np.zeros(0, dtype=np.int64)}
    return {"users": res.users, **{k: np.asarray(v, dtype=np.float32)
                                   for k, v in res.per_user.items()}}


def save_per_user(path: Path, by_subset: dict[str, dict[str, np.ndarray]]) -> None:
    flat = {f"{sub}/{key}": arr for sub, d in by_subset.items() for key, arr in d.items()}
    np.savez_compressed(path, **flat)


def load_per_user(path: Path) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as z:
        for name in z.files:
            sub, key = name.split("/", 1)
            out.setdefault(sub, {})[key] = z[name]
    return out


def load_results(results_dir: str | Path, split: str = "test",
                 split_key: str | None = None) -> list[dict]:
    """Every run record for one split, each with lazy `per_user_path` and `recs_path`.

    With `split_key`, records made on a different split (another dataset, or written before
    records carried a key) are dropped with a warning: pairing a synthetic run with a real
    one would silently compare different users that happen to share indices.
    """
    root = Path(results_dir)
    out, stale = [], []
    for p in sorted(root.glob(f"*__{split}*.json")):
        rec = json.loads(p.read_text())
        if split_key is not None and rec.get("split_key") != split_key:
            stale.append(f"{p.stem} (split_key={rec.get('split_key')})")
            continue
        rec["stem"] = p.stem
        rec["per_user_path"] = root / "peruser" / f"{p.stem}.npz"
        rec["recs_path"] = root / "recs" / f"{p.stem}.npz"
        out.append(rec)
    if stale:
        print(f"[load_results] WARNING: dropped {len(stale)} record(s) whose split_key is not "
              f"{split_key!r}: {', '.join(stale)}")
    return out
