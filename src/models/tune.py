"""Optuna search for the classical models on the validation split.

Why val only: the test day must stay untouched until the final run, so tune() refuses a
split built with mode="test". The objective is the benchmark's headline metric, Listen+
NDCG@10, over (optionally a seeded subsample of) the validation users.

CLI (writes {model: best_cfg} JSON for the runner plus one CSV row per trial):
    python -m src.models.tune --data data/raw/50m --span-days 200 400 \\
        --models decaypop,history,itemknn,ials,bpr --trials 20 --max-users 3000 \\
        --out results/tuned_cfg.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import optuna
import pandas as pd

from src.data.types import Split
from src.eval.metrics import evaluate
from src.models.audioknn import AudioKNN
from src.models.base import Recommender
from src.models.history import UserHistory
from src.models.itemknn import ItemKNN
from src.models.mf import BPR, IALS
from src.models.pop import DecayPop, MostPop, Random

MODELS: dict[str, type[Recommender]] = {
    "random": Random, "mostpop": MostPop, "decaypop": DecayPop, "history": UserHistory,
    "itemknn": ItemKNN, "ials": IALS, "bpr": BPR, "audioknn": AudioKNN,
}

RUNNER_KEYS = {"seed", "num_threads"}  # passed to every model; dropped where not accepted
NO_DECAY_HOURS = 1e5  # ~11 years: the top of each half-life range means "no decay"
KNN_MAX_NEIGHBORS = 200  # ItemKNN similarity is fit once at this n, then truncated per trial

SPACES: dict[str, Callable[[optuna.Trial], dict]] = {
    "decaypop": lambda t: {"half_life_hours": t.suggest_float("half_life_hours", 1, 24 * 60, log=True)},
    "history": lambda t: {
        "half_life_hours": t.suggest_float("half_life_hours", 1, NO_DECAY_HOURS, log=True),
        "pop_half_life_hours": t.suggest_float("pop_half_life_hours", 1, 24 * 60, log=True)},
    "itemknn": lambda t: {
        "n_neighbors": t.suggest_int("n_neighbors", 10, KNN_MAX_NEIGHBORS - 1, log=True),
        "half_life_hours": t.suggest_float("half_life_hours", 1, NO_DECAY_HOURS, log=True),
        "keep_self": t.suggest_categorical("keep_self", [True, False])},
    "ials": lambda t: {
        "factors": t.suggest_categorical("factors", [32, 64, 128]),
        "regularization": t.suggest_float("regularization", 1e-3, 1.0, log=True),
        "alpha": t.suggest_float("alpha", 0.1, 100.0, log=True),
        "iterations": t.suggest_int("iterations", 5, 20),
        "log_counts": t.suggest_categorical("log_counts", [False, True])},
    "audioknn": lambda t: {
        "half_life_hours": t.suggest_float("half_life_hours", 1, NO_DECAY_HOURS, log=True),
        "pop_blend": t.suggest_float("pop_blend", 0.0, 2.0)},
    "bpr": lambda t: {
        "factors": t.suggest_categorical("factors", [32, 64, 128]),
        "learning_rate": t.suggest_float("learning_rate", 1e-3, 0.1, log=True),
        "regularization": t.suggest_float("regularization", 1e-4, 0.1, log=True),
        "iterations": t.suggest_int("iterations", 20, 200, log=True)},
}


def fit_model(name: str, split: Split, train_filter: str = "all", **cfg) -> Recommender:
    """Fit MODELS[name], dropping runner keys (seed, num_threads) it does not take.

    Any other unknown key still reaches fit() and raises TypeError.
    """
    params = inspect.signature(MODELS[name].fit).parameters
    cfg = {k: v for k, v in cfg.items() if k in params or k not in RUNNER_KEYS}
    return MODELS[name]().fit(split, train_filter, **cfg)


def val_ndcg(model: Recommender, split: Split, users: np.ndarray, k: int = 10) -> float:
    """Listen+ NDCG@k of a fitted model on the given (validation) users."""
    recs = model.recommend(users, k, split)
    return evaluate(recs, users, split.targets, split.n_items, ks=(k,)).means[f"ndcg@{k}"]


def eval_users(split: Split, max_users: int | None, seed: int) -> np.ndarray:
    """All validation users, or a seeded subsample to keep each trial cheap."""
    users = split.eval_users().to_numpy()
    if max_users is None or len(users) <= max_users:
        return users
    return np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))


def trial_fitter(model: str, split: Split, train_filter: str,
                 fixed: dict) -> Callable[[dict], Recommender]:
    """cfg -> fitted model. ItemKNN reuses one similarity fit at KNN_MAX_NEIGHBORS for every
    trial (only neighbours, keep_self and the profile change), which turns 20 x the
    sum_u |I_u|^2 product into 1 x; every other model is refit from scratch."""
    if model != "itemknn":
        return lambda cfg: fit_model(model, split, train_filter, **fixed, **cfg)
    base = fit_model("itemknn", split, train_filter, **fixed,
                     n_neighbors=KNN_MAX_NEIGHBORS, keep_self=True)
    seed = fixed.get("seed", 0)

    def fit(cfg: dict) -> Recommender:
        m = base.with_neighbors(cfg["n_neighbors"], cfg["keep_self"])
        return m.set_state(split, train_filter, "all", cfg["half_life_hours"],
                           fixed.get("pop_half_life_hours", 24.0), seed)
    return fit


def tune(model: str, split: Split, n_trials: int = 20, train_filter: str = "all",
         fixed: dict | None = None, max_users: int | None = None, seed: int = 0,
         timeout: float | None = None) -> tuple[dict, pd.DataFrame]:
    """TPE search over SPACES[model]; returns (best config incl. `fixed`, trials frame).

    `fixed` holds settings that are not searched (seed, num_threads, max_user_items, ...).
    The trials frame has one row per trial with params_* columns and `value` = val NDCG@10.
    """
    if split.mode != "val":
        raise ValueError("tune on the validation split (mode='val'), never on test")
    fixed = {"seed": seed, **(fixed or {})}
    users = eval_users(split, max_users, seed)
    fit = trial_fitter(model, split, train_filter, fixed)

    def objective(trial: optuna.Trial) -> float:
        return val_ndcg(fit(SPACES[model](trial)), split, users)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    return {**fixed, **study.best_params}, study.trials_dataframe()


def trial_rows(model: str, trials: pd.DataFrame) -> pd.DataFrame:
    """One CSV row per trial: model, trial, params (JSON), ndcg@10."""
    pcols = [c for c in trials.columns if c.startswith("params_")]
    params = [json.dumps({c[7:]: _plain(r[c]) for c in pcols}) for _, r in trials.iterrows()]
    return pd.DataFrame({"model": model, "trial": trials["number"], "params": params,
                         "ndcg@10": trials["value"]})


def _plain(v):
    """numpy scalars -> Python, so json.dumps accepts them."""
    return v.item() if hasattr(v, "item") else v


def main(argv: list[str] | None = None) -> None:
    from src.experiments.run import load_split  # runner owns the split cache format

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="dir with multi_event.parquet")
    ap.add_argument("--span-days", nargs=2, type=float, default=[200, 400])
    ap.add_argument("--models", default="decaypop,history,itemknn,ials,bpr")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--max-users", type=int, default=3000)
    ap.add_argument("--train-filter", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="num_threads for iALS/BPR")
    ap.add_argument("--itemknn-max-user-items", type=int, default=None,
                    help="fixed (not searched) ItemKNN history cap; pass the same to the runner")
    ap.add_argument("--cache", default="results/_cache")
    ap.add_argument("--out", default="results/tuned_cfg.json")
    ap.add_argument("--trials-csv", default=None,
                    help="default: tuning_trials.csv next to --out")
    args = ap.parse_args(argv)

    split = load_split(args.data, tuple(args.span_days), "val", Path(args.cache))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, rows = {}, []
    for model in args.models.split(","):
        fixed = {"num_threads": args.threads}
        if model == "audioknn":
            fixed["data_root"] = args.data  # where embeddings.parquet lives
        if model == "itemknn" and args.itemknn_max_user_items is not None:
            fixed["max_user_items"] = args.itemknn_max_user_items
        t0 = time.time()
        cfg, trials = tune(model, split, args.trials, args.train_filter, fixed,
                           args.max_users, args.seed)
        best[model] = {k: _plain(v) for k, v in cfg.items() if k not in RUNNER_KEYS}
        rows.append(trial_rows(model, trials))
        print(f"[tune] {model}: ndcg@10={trials['value'].max():.4f} {best[model]} "
              f"({time.time() - t0:.0f}s)")
    # Merge with earlier tuning so re-tuning one model keeps the others' configs.
    prev = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**prev, **best}, indent=2))
    csv = Path(args.trials_csv) if args.trials_csv else out.with_name("tuning_trials.csv")
    new_rows = pd.concat(rows)
    if csv.exists():
        old_rows = pd.read_csv(csv)
        new_rows = pd.concat([old_rows[~old_rows["model"].isin(best)], new_rows])
    new_rows.to_csv(csv, index=False)
    print(f"[tune] wrote {out} and {csv}")


if __name__ == "__main__":
    main()
