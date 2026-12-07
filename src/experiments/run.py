"""Experiment runner: every model x train_filter x seed on one split, evaluated on every subset.

    python -m src.experiments.run --data data/synth --span-days 20 80 \
        --models mostpop,decaypop,history,itemknn,ials,bpr,sasrec,sid_sasrec \
        --filters all,organic,recommended,weighted:0.5 --split test --out results/ --seeds 0

Outputs per run (stem = <model>__<filter>__<split>[__s<seed>], ':' in filters becomes '-'):
  results/<stem>.json          metrics per test subset + timing + peak RSS
  results/recs/<stem>.npz      users, top-k recs (so report/ranker never refit a model)
  results/peruser/<stem>.npz   per-user metric arrays per subset (for bootstrap tests)
Completed runs are skipped unless --force, so a crashed sweep resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl
import psutil

from src.data.types import Split
from src.experiments import evalio
from src.experiments.registry import ModelSpec, available, call_with_supported

SUBSETS = ("all", "organic", "recommended", "repeat", "novel", "tail",
           "organic_repeat", "organic_novel", "recommended_repeat", "recommended_novel")
HEAD_SHARE = 0.8  # "head" = most-played items that together hold 80% of train Listen+ plays


# ---------------------------------------------------------------- splits

def load_split(data: str, span_days: tuple[float, float], mode: str, cache_dir: Path) -> Split:
    """Build a temporal split once and cache it; the 50M-event load dominates small runs.

    Embedding item ids join the catalog so coverage is measured over the paper's full |I|.
    """
    from src.data import load, split as S

    src = Path(data, "multi_event.parquet")
    span = tuple(float(x) for x in span_days)  # (20, 80) and (20.0, 80.0) share one cache
    # Content-based (size + span), not path/mtime: the same file on the laptop and on a
    # GPU pod must get the same key so their results can share one results folder.
    key = hashlib.md5(f"{src.name}|{src.stat().st_size}|{span}".encode())
    path = cache_dir / f"split_{mode}_{key.hexdigest()[:10]}"
    if (path / "split.json").exists():
        split = S.load_split(path)
        split.meta["split_key"] = key.hexdigest()[:10]
        return split
    t0 = time.time()
    events = load.load_events(data, expected_span_days=tuple(span_days))
    emb = Path(data, "embeddings.parquet")
    emb_ids = (pl.read_parquet(emb, columns=["item_id"])["item_id"].to_numpy()
               if emb.exists() else None)
    split = S.global_temporal_split(events, embedding_item_ids=emb_ids, mode=mode)
    S.save_split(split, path)
    split.meta["split_key"] = key.hexdigest()[:10]
    print(f"[split] built {mode} split in {time.time() - t0:.1f}s -> {path}")
    return split


def item_popularity(split: Split) -> np.ndarray:
    """Train Listen+ count per item, for the logpop@k / gini@k popularity-bias metrics."""
    i = split.train_listens_plus.get_column("i").to_numpy()
    return np.bincount(i, minlength=split.n_items)


def eval_users(split: Split, max_users: int | None, seed: int = 0) -> np.ndarray:
    """Evaluated users; a fixed-seed subsample when CPU time demands it (same users for all runs)."""
    users = split.eval_users("listen_plus").to_numpy().astype(np.int64)
    if max_users and len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    return users


# ---------------------------------------------------------------- resources

def _rss_mb() -> float:
    """Current resident set size in MB (psutil works on Linux and Windows)."""
    return psutil.Process().memory_info().rss / 2**20


@contextmanager
def peak_rss(interval: float = 0.05):
    """Sample RSS in a thread: ru_maxrss is a process-lifetime peak, useless for run N of a sweep."""
    box = {"peak_mb": _rss_mb()}
    stop = threading.Event()

    def poll():
        while not stop.wait(interval):
            box["peak_mb"] = max(box["peak_mb"], _rss_mb())

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    try:
        yield box
    finally:
        stop.set()
        t.join()
        box["peak_mb"] = round(max(box["peak_mb"], _rss_mb()), 1)


# ---------------------------------------------------------------- one run

def split_key(split: Split) -> str:
    """Identifies the dataset a split came from, so cached runs from another dataset
    (e.g. the synthetic stand-in) are never mistaken for real-data results."""
    return split.meta.get("split_key", "unknown")


def run_stem(model: str, train_filter: str, split_mode: str, seed: int, tag: str = "") -> str:
    stem = f"{model}__{train_filter.replace(':', '-')}__{split_mode}"
    stem = stem if seed == 0 else f"{stem}__s{seed}"
    return f"{stem}__{tag}" if tag else stem


def supports_filter(spec: ModelSpec, train_filter: str) -> bool:
    """A model opts out of "weighted:<w>" with `supports_weights = False`: one that ignores
    filter_train's weight column would silently reproduce its 'all' run."""
    if not train_filter.startswith("weighted:"):
        return True
    return bool(getattr(spec.cls, "supports_weights", True))


def recommend_chunked(model, users: np.ndarray, k: int, split: Split, chunk: int) -> np.ndarray:
    out = [np.asarray(model.recommend(users[s:s + chunk], k, split))
           for s in range(0, len(users), chunk)]
    return np.concatenate(out).astype(np.int32)


def fit_and_recommend(spec: ModelSpec, split: Split, train_filter: str, users: np.ndarray,
                      k: int, cfg: dict, chunk: int) -> tuple[np.ndarray, dict]:
    model = spec.build()
    with peak_rss() as mem:
        t0 = time.perf_counter()
        call_with_supported(model.fit, split, train_filter, **cfg)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        recs = recommend_chunked(model, users, k, split, chunk)
        rec_s = time.perf_counter() - t0
    if recs.shape != (len(users), k):
        raise ValueError(f"recommend returned {recs.shape}, expected {(len(users), k)}")
    timing = {"fit_s": round(fit_s, 3), "recommend_ms_per_user": round(1e3 * rec_s / len(users), 4),
              "peak_rss_mb": mem["peak_mb"]}
    extra = getattr(model, "report", None)
    if callable(extra):  # e.g. ranker feature importances
        timing["model_report"] = extra()
    return recs, timing


def tail_items(pop: np.ndarray, head_share: float = HEAD_SHARE) -> np.ndarray:
    """Boolean mask of long-tail items: outside the short head holding `head_share` of plays.
    Items never played in train are tail too (that is where content-based SIDs should help)."""
    order = np.argsort(-pop, kind="stable")
    n_head = int(np.searchsorted(np.cumsum(pop[order]), head_share * pop.sum())) + 1
    tail = np.ones(len(pop), dtype=bool)
    tail[order[:n_head]] = False
    return tail


def subset_arg(subset: str, pop: np.ndarray):
    """Subset name for src.eval, or a callable for subsets the eval area does not define."""
    if subset == "all":
        return None
    if subset == "tail":
        mask = tail_items(pop)

        def tail(t: pl.DataFrame) -> pl.DataFrame:
            return t.filter(pl.Series(mask[t["i"].to_numpy()]))
        return tail
    return subset


def evaluate_subsets(recs: np.ndarray, users: np.ndarray, split: Split,
                     subsets: tuple[str, ...]) -> tuple[dict, dict]:
    """Metrics per test subset; returns (json payloads, per-user arrays)."""
    payloads, per_user = {}, {}
    pop = item_popularity(split)
    for subset in subsets:
        res = evalio.evaluate(recs, users, split.targets, split.n_items,
                              subset=subset_arg(subset, pop), item_pop=pop)
        payloads[subset] = evalio.payload(res)
        per_user[subset] = evalio.per_user(res)
    return payloads, per_user


def run_one(spec: ModelSpec, split: Split, train_filter: str, seed: int, users: np.ndarray,
            args, cfg: dict) -> dict:
    out = Path(args.out)
    stem = run_stem(spec.name, train_filter, split.mode, seed, args.tag)
    recs, timing = fit_and_recommend(spec, split, train_filter, users, args.k,
                                     {**cfg, "seed": seed}, args.chunk)
    payloads, per_user = evaluate_subsets(recs, users, split, tuple(args.subsets))
    (out / "recs").mkdir(parents=True, exist_ok=True)
    (out / "peruser").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "recs" / f"{stem}.npz", users=users, recs=recs)
    evalio.save_per_user(out / "peruser" / f"{stem}.npz", per_user)
    record = {"model": spec.name, "train_filter": train_filter, "split": split.mode,
              "split_key": split_key(split), "n_items": int(split.n_items), "tag": args.tag,
              "seed": seed, "n_eval_users": int(len(users)), "k": args.k,
              "cfg": {k: v for k, v in cfg.items() if not isinstance(v, Split)},
              **timing, "subsets": payloads}
    with open(out / f"{stem}.json", "w") as f:
        json.dump(record, f, indent=1, default=float)
    return record


# ---------------------------------------------------------------- sweep

def parse_cfg(items: list[str]) -> dict[str, dict]:
    """--cfg sasrec.epochs=5 itemknn.k=200 -> {"sasrec": {"epochs": 5}, ...}."""
    out: dict[str, dict] = {}
    for item in items:
        key, val = item.split("=", 1)
        model, param = key.split(".", 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        out.setdefault(model, {})[param] = val
    return out


def load_cfg_file(path: str | None) -> dict[str, dict]:
    """Tuned configs written by `python -m src.models.tune` ({model: {param: value}})."""
    if not path:
        return {}
    cfg = json.loads(Path(path).read_text())
    print(f"[cfg] loaded tuned configs for {sorted(cfg)} from {path}")
    return {m: dict(c) for m, c in cfg.items()}


def log(out: Path, entry: dict) -> None:
    with open(out / "run_log.jsonl", "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def sweep(args) -> list[dict]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs, missing = available(args.models)
    for m, why in missing.items():
        print(f"[skip] {why}")
        log(out, {"model": m, "status": "unavailable", "reason": why})
    if not specs:
        return []
    split = load_split(args.data, args.span_days, args.split, out / "_cache")
    users = eval_users(split, args.max_users)
    print(f"[split] {split.mode}: {split.n_users} users, {split.n_items} items, "
          f"{len(users)} evaluated")
    model_cfg = load_cfg_file(args.cfg_file)
    for m, c in parse_cfg(args.cfg).items():   # --cfg overrides the file
        model_cfg.setdefault(m, {}).update(c)
    records = []
    for spec in specs:
        # data_root lets content models (sid_sasrec) find embeddings.parquet
        cfg = {"data_root": args.data, "num_threads": args.threads,
               **model_cfg.get(spec.name, {})}
        if "sid_path" in inspect.signature(spec.cls.fit).parameters:
            # Semantic IDs depend only on the catalog, so one RQ-VAE serves every filter/split
            cfg.setdefault("sid_path", str(out / "_cache" / f"sids_{split.n_items}.npy"))
        if spec.name == "ranker":
            # the ranker's retrievers must be configured exactly like the standalone rows
            cfg.setdefault("retriever_cfg", {m: c for m, c in model_cfg.items() if m != "ranker"})
            cfg.setdefault("results_dir", str(out))  # where it finds standalone SASRec epochs
        if getattr(spec.cls, "needs_val_split", False) and split.mode == "test":
            cfg["val_split"] = load_split(args.data, args.span_days, "val", out / "_cache")
        for train_filter in args.filters:
            for seed in args.seeds:
                records += run_logged(spec, split, train_filter, seed, users, args, cfg)
    return records


def run_logged(spec, split, train_filter, seed, users, args, cfg) -> list[dict]:
    out = Path(args.out)
    stem = run_stem(spec.name, train_filter, split.mode, seed, args.tag)
    if not supports_filter(spec, train_filter):
        print(f"[skip] {stem}: model sets supports_weights = False")
        return []
    if (out / f"{stem}.json").exists() and not args.force:
        cached = json.loads((out / f"{stem}.json").read_text()).get("split_key")
        if cached != split_key(split):
            raise SystemExit(f"{out}/{stem}.json was produced on a different dataset "
                             f"(split_key {cached} != {split_key(split)}). Use another --out.")
        print(f"[done] {stem} (cached; --force to rerun)")
        return []
    try:
        rec = run_one(spec, split, train_filter, seed, users, args, cfg)
    except Exception as e:  # one broken model must not end an overnight sweep
        print(f"[fail] {stem}: {e!r}")
        log(out, {"stem": stem, "status": "failed", "error": repr(e),
                  "trace": traceback.format_exc()})
        return []
    ndcg = rec["subsets"].get("all", {}).get("means", {}).get("ndcg@10", float("nan"))
    print(f"[ok]   {stem}: ndcg@10={ndcg:.4f} fit={rec['fit_s']:.1f}s "
          f"rec={rec['recommend_ms_per_user']:.2f}ms/user rss={rec['peak_rss_mb']:.0f}MB")
    log(out, {"stem": stem, "status": "ok", "fit_s": rec["fit_s"],
              "recommend_ms_per_user": rec["recommend_ms_per_user"],
              "peak_rss_mb": rec["peak_rss_mb"]})
    return [rec]


def reevaluate(args) -> int:
    """Recompute every saved run's metrics from its recs npz (new subsets, eval fixes)
    without refitting any model."""
    out = Path(args.out)
    split = load_split(args.data, args.span_days, args.split, out / "_cache")
    n = 0
    for path in sorted(out.glob(f"*__{args.split}*.json")):
        rec = json.loads(path.read_text())
        if rec.get("split_key", split_key(split)) != split_key(split):
            print(f"[reeval] skip {path.name}: produced on another dataset")
            continue
        rec["split_key"], rec["n_items"] = split_key(split), int(split.n_items)
        z = np.load(out / "recs" / f"{path.stem}.npz")
        rec["subsets"], per_user = evaluate_subsets(z["recs"], z["users"], split,
                                                    tuple(args.subsets))
        evalio.save_per_user(out / "peruser" / f"{path.stem}.npz", per_user)
        path.write_text(json.dumps(rec, indent=1, default=float))
        n += 1
    print(f"[reeval] {n} runs re-evaluated on {args.subsets}")
    return n


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/raw/50m")
    ap.add_argument("--span-days", type=float, nargs=2, default=(200, 400))
    ap.add_argument("--models", type=lambda s: s.split(","),
                    default="mostpop,decaypop,history,itemknn,ials,bpr,sasrec,sid_sasrec,sid_only_sasrec")
    ap.add_argument("--filters", type=lambda s: s.split(","), default="all")
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--subsets", type=lambda s: s.split(","), default=",".join(SUBSETS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default="0")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--max-users", type=int, default=None,
                    help="evaluate a fixed random subsample of users (CPU budget)")
    ap.add_argument("--chunk", type=int, default=2048, help="users per recommend() call")
    ap.add_argument("--cfg", nargs="*", default=[], help="model.param=value overrides")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 0)),
                    help="num_threads for CPU models (0 = all cores)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cfg-file", default=None,
                    help="JSON {model: cfg} from src.models.tune; --cfg overrides it")
    ap.add_argument("--tag", default="",
                    help="suffix for result names, e.g. 'state-organic' for ablations")
    ap.add_argument("--reeval", action="store_true",
                    help="re-evaluate saved recs in --out on --subsets; no fitting")
    return ap


def main(argv: list[str] | None = None) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args = build_parser().parse_args(argv)
    if args.reeval:
        reevaluate(args)
        return []
    return sweep(args)


if __name__ == "__main__":
    main()
