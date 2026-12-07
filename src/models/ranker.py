"""Second-stage LambdaMART ranker over the union of first-stage candidates.

Pipeline (the standard two-stage production setup):
  1. Retrievers (ItemKNN, SASRec, UserHistory, DecayPop; whichever import) each return their
     top-100 for a user. The union is the candidate set (100 to 400 items per user).
  2. Features per (user, candidate): each retriever's rank and within-user z-scored score, item popularity
     (all / organic-only / last day), the user's play count and recency for the item,
     item organic share, user organic share.
  3. LightGBM LambdaRank is trained on the VALIDATION window: retrievers are fit on the val
     split's train side, labels are the val window's Listen+ targets. The test split's
     retrievers are refit on the full test-side train data, and the ranker scores their
     candidates. Training on the test window would leak labels into the model.
  4. Retrievers use the standalone runs' configs (`retriever_cfg`, the tuned configs) and
     the same train_filter / state_filter, so "ranker vs its retrievers" compares like with
     like. SASRec-family retrievers train a FIXED epoch count on both sides with no
     early stopping: early-stopping the val-side SASRec on the val targets (the LambdaRank
     labels) would make its features look better on val than on test.

The Recommender API returns indices only, so retriever scores come from fitted attributes
the classical models expose (see `pair_scores`); a retriever without them contributes its
rank alone.

Feature groups (cfg `feature_groups`, for the ablation in report.ranker_feature_ablation).
Each group is there because an EDA finding (src/eda/eda.py, sections a-h) says it should
carry signal the retrievers' scores miss:

| group      | features                                             | motivating EDA finding |
|------------|------------------------------------------------------|------------------------|
| retrieval  | score_<r>, rank_<r>, n_retrievers (always on)        | none: the candidate generators themselves |
| habit      | ui_plays, ui_hours_since, user_n_plays               | (g) re-listen rate: most Listen+ targets are repeats, so how often and how recently the user played the item should rank them |
| popularity | pop_all, pop_lastday                                 | (b) events per day and (d) long-tail rank-frequency: a short head holds most plays, and daily volume shifts, so overall and last-day counts differ |
| source     | pop_organic, item_organic_share, user_organic_share  | (e) organic vs recommended concentration: recommended plays are more concentrated on the head, so an item's / user's organic share separates the two behaviours |

Gain importance alone says what the trees split on, not what the ranker needs; dropping a
group and re-running (paired over the same users) answers the second question.
"""
from __future__ import annotations

import numpy as np
import polars as pl

import json
from pathlib import Path

from src.data.types import Split
from src.models.base import Recommender, filter_train
from src.models.pop import chunks_by_cost

RETRIEVERS = ("itemknn", "sasrec", "history", "decaypop")
DAY, HOUR = 86_400, 3_600

# Non-retrieval features by group; retrieval columns are named per retriever (see
# `feature_group`). Order is the ablation's nesting order: retrieval < +habit < +popularity.
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "retrieval": ("n_retrievers",),          # plus every score_<r> / rank_<r>
    "habit": ("ui_plays", "ui_hours_since", "user_n_plays"),
    "popularity": ("pop_all", "pop_lastday"),
    "source": ("pop_organic", "item_organic_share", "user_organic_share"),
}
ALL_GROUPS = tuple(FEATURE_GROUPS)


def feature_group(col: str) -> str:
    """The one group a feature column belongs to; raises for an unmapped column so a new
    feature cannot slip into every ablation arm unnoticed."""
    if col.startswith(("score_", "rank_")):
        return "retrieval"
    hits = [g for g, cols in FEATURE_GROUPS.items() if col in cols]
    if len(hits) != 1:
        raise KeyError(f"feature {col!r} maps to {hits or 'no group'}; add it to FEATURE_GROUPS")
    return hits[0]


def parse_groups(groups) -> tuple[str, ...]:
    """["retrieval", "habit"] or "retrieval,habit" (None = all) -> groups in canonical order.
    Retrieval is always on: without it the ranker cannot tell candidates' sources apart."""
    if groups is None:
        return ALL_GROUPS
    names = {g.strip() for g in (groups.split(",") if isinstance(groups, str) else groups)}
    unknown = names - set(ALL_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}; known: {list(ALL_GROUPS)}")
    return tuple(g for g in ALL_GROUPS if g in names | {"retrieval"})


# ---------------------------------------------------------------- candidates

def gather_csr(M, users: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """M[users[r], cand[r, j]] for a CSR matrix, as a dense [n, m] float array."""
    rows = np.repeat(np.asarray(users), cand.shape[1])
    return np.asarray(M[rows, cand.ravel()]).reshape(cand.shape).astype(np.float32)


def dense_scores_at(model, users: np.ndarray, cand: np.ndarray, split: Split,
                    chunk: int) -> np.ndarray:
    """model.score(users, split, items) restricted to each chunk's candidate union, so a
    1M-item catalog never needs a dense [users, n_items] block."""
    out = []
    for s in range(0, len(users), chunk):
        c = cand[s:s + chunk]
        uniq = np.unique(c)
        S = np.asarray(model.score(users[s:s + chunk], split, items=uniq))
        out.append(np.take_along_axis(S, np.searchsorted(uniq, c), axis=1))
    return np.concatenate(out).astype(np.float32)


def pair_scores(model, users: np.ndarray, cand: np.ndarray, split: Split,
                chunk: int = 256) -> np.ndarray | None:
    """Retriever score for each (user, candidate), or None if the model hides its scores."""
    if hasattr(model, "score_pairs"):
        return np.asarray(model.score_pairs(users, cand, split), dtype=np.float32)
    if hasattr(model, "profile_") and hasattr(model, "sim_"):       # ItemKNN: P @ S
        return itemknn_pair_scores(model, users, cand)
    if hasattr(model, "history_"):                                    # UserHistory
        return gather_csr(model.history_, users, cand)
    if callable(getattr(model, "score", None)):                       # SASRec family
        return dense_scores_at(model, users, cand, split, chunk)
    if hasattr(model, "scores_"):                                     # DecayPop
        return np.asarray(model.scores_, dtype=np.float32)[cand]
    return None


def itemknn_pair_scores(model, users: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """(P @ S)[u, cand] in user chunks whose product nonzeros stay under the model's
    `block_budget` (as ItemKNN.recommend does): a fixed user count lets a chunk of heavy
    users build a multi-GB CSR on Yambda."""
    P, S = model.profile_[np.asarray(users)], model.sim_
    hit = P.copy()
    hit.data[:] = 1
    cost = np.minimum(hit @ np.diff(S.indptr), S.shape[1])   # upper bound on row nnz
    budget = float(getattr(model, "block_budget", 1e7))
    out = [gather_csr((P[rows] @ S).tocsr(), np.arange(len(rows)), cand[rows])
           for rows in chunks_by_cost(cost, budget)]
    return np.concatenate(out) if out else np.empty(cand.shape, np.float32)


def standardize_rows(scores: np.ndarray) -> np.ndarray:
    """Z-score each user's retrieved scores.

    Why: the ranker learns on retrievers fit to the val split and is applied to retrievers
    refit on the test split. A neural model's raw logits shift scale between two trainings,
    so thresholds learned on val logits do not transfer; the within-user shape does.
    """
    s = scores.astype(np.float64)
    mu, sd = s.mean(axis=1, keepdims=True), s.std(axis=1, keepdims=True)
    return ((s - mu) / np.where(sd > 0, sd, 1.0)).astype(np.float32)


def candidates(retrievers: dict[str, Recommender], users: np.ndarray, split: Split,
               n: int) -> pl.DataFrame:
    """Union of every retriever's top-n: one row per (u, i) with rank_<r> and score_<r>.

    Missing ranks are n (just past the list), missing scores are null (LightGBM learns a
    direction for missing values, so "not retrieved" is its own signal).
    """
    frames = []
    for name, model in retrievers.items():
        recs = np.asarray(model.recommend(users, n, split))
        scores = pair_scores(model, users, recs, split)
        cols = {"u": np.repeat(users, n).astype(np.int32), "i": recs.ravel().astype(np.int32),
                f"rank_{name}": np.tile(np.arange(n, dtype=np.int16), len(users))}
        if scores is not None:
            cols[f"score_{name}"] = standardize_rows(scores).ravel()
        frames.append(pl.DataFrame(cols))
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, on=["u", "i"], how="full", coalesce=True)
    rank_cols = [c for c in out.columns if c.startswith("rank_")]
    return (out.with_columns([pl.col(c).fill_null(n) for c in rank_cols])
            .with_columns(pl.sum_horizontal([(pl.col(c) < n).cast(pl.Int8) for c in rank_cols])
                          .alias("n_retrievers"))
            .sort("u", "i"))


# ---------------------------------------------------------------- features

def item_features(lp: pl.DataFrame, cutoff: int) -> pl.DataFrame:
    """Popularity overall, organic-only and in the last day before the cutoff."""
    return (lp.group_by("i").agg(
        pl.len().alias("pop_all"),
        pl.col("is_organic").sum().alias("pop_organic"),
        (pl.col("ts") >= cutoff - DAY).sum().alias("pop_lastday"))
        .with_columns((pl.col("pop_organic") / pl.col("pop_all")).alias("item_organic_share")))


def user_item_features(lp: pl.DataFrame, users: pl.DataFrame, cutoff: int) -> pl.DataFrame:
    """The user's own Listen+ count and hours since last Listen+ for each item they played."""
    return (lp.join(users, on="u", how="semi").group_by("u", "i").agg(
        pl.len().alias("ui_plays"),
        ((cutoff - pl.col("ts").max()) / HOUR).alias("ui_hours_since")))


def user_features(lp: pl.DataFrame) -> pl.DataFrame:
    return lp.group_by("u").agg(pl.len().alias("user_n_plays"),
                                pl.col("is_organic").mean().alias("user_organic_share"))


def add_features(cand: pl.DataFrame, split: Split, train_filter: str) -> pl.DataFrame:
    """Join every feature group onto the candidate frame.

    Statistics come from the same filtered Listen+ events the retrievers saw, so an
    organic-only ranker never sees a recommended event.
    """
    lp = filter_train(split, train_filter if not train_filter.startswith("weighted") else "all")
    users = cand.select("u").unique()
    return (cand
            .join(item_features(lp, split.cutoff_ts), on="i", how="left")
            .join(user_item_features(lp, users, split.cutoff_ts), on=["u", "i"], how="left")
            .join(user_features(lp), on="u", how="left")
            .with_columns(pl.col("pop_all", "pop_organic", "pop_lastday", "ui_plays")
                          .fill_null(0))
            .sort("u", "i"))  # LambdaRank groups and labels rely on this order


def labels(cand: pl.DataFrame, split: Split) -> np.ndarray:
    pos = (split.targets.filter(pl.col("target_type") == "listen_plus")
           .select("u", "i").unique().with_columns(pl.lit(1, pl.Int8).alias("y")))
    return (cand.join(pos, on=["u", "i"], how="left", maintain_order="left")["y"]
            .fill_null(0).to_numpy())


# ---------------------------------------------------------------- model

class LambdaRanker(Recommender):
    """LightGBM LambdaRank over retriever candidates. fit() needs `val_split` (the runner
    passes it because `needs_val_split` is set)."""
    name = "ranker"
    needs_val_split = True
    supports_weights = True  # the filter is passed through to every retriever

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            val_split: Split | None = None, retrievers: tuple[str, ...] = RETRIEVERS,
            n_candidates: int = 100, max_train_users: int = 5000,
            retriever_cfg: dict | None = None, sasrec_epochs: int | None = None,
            results_dir: str = "results", lgb_params: dict | None = None, seed: int = 0,
            num_threads: int = 0, feature_groups=None, **cfg) -> "LambdaRanker":
        """retriever_cfg: {model: cfg} as used for the standalone runs (the tuned configs).
        sasrec_epochs: fixed epoch count for SASRec-family retrievers; None reads the
        standalone run's chosen epoch from results_dir (see `fixed_epochs`).
        feature_groups: subset of FEATURE_GROUPS (list or comma string); None = all."""
        if val_split is None or split.mode != "test":
            raise ValueError("ranker trains on a val split and applies to a test split: "
                             "call fit(test_split, val_split=...)")
        self.train_filter, self.state_filter, self.n = train_filter, state_filter, n_candidates
        self.feature_groups_ = parse_groups(feature_groups)
        base = {"seed": seed, "num_threads": num_threads, **cfg}
        self.retriever_names_ = available_retrievers(retrievers)
        self.retriever_cfg_ = retriever_configs(
            self.retriever_names_, base, retriever_cfg or {},
            lambda name, c: fixed_epochs(name, train_filter, c, sasrec_epochs, results_dir,
                                         val_split.meta.get("split_key")))
        val_models = fit_retrievers(self.retriever_cfg_, val_split, train_filter, state_filter)
        self.val_early_stopped_ = {n: m.early_stopped for n, m in val_models.items()
                                   if hasattr(m, "early_stopped")}
        users = sample_users(val_split, max_train_users, seed)
        X, y, groups = self._training_data(val_models, users, val_split)
        self.model_ = train_lambdarank(X, y, groups, seed, num_threads, lgb_params or {})
        self.features_ = list(X.columns)
        self.retrievers_ = fit_retrievers(self.retriever_cfg_, split, train_filter, state_filter)
        self.fallback_ = np.argsort(-np.bincount(
            filter_train(split, "all")["i"].to_numpy(), minlength=split.n_items))[:4 * n_candidates]
        return self

    def _training_data(self, models, users, val_split):
        """Candidate features and labels on the val window; only users with a hit in the
        candidate union carry LambdaRank gradient, so the rest are dropped."""
        cand = add_features(candidates(models, users, val_split, self.n), val_split,
                            self.train_filter)
        y = labels(cand, val_split)
        hit_users = cand.filter(pl.Series(y > 0)).select("u").unique()
        n_pos_total = (val_split.targets.filter(pl.col("target_type") == "listen_plus")
                       .join(pl.DataFrame({"u": users.astype(np.int32)}), on="u", how="semi").height)
        keep = cand["u"].is_in(hit_users["u"].implode()).to_numpy()
        cand, y = cand.filter(pl.Series(keep)), y[keep]
        self.train_info_ = {"n_train_users": int(hit_users.height), "n_rows": int(len(y)),
                            "positive_rate": float(y.mean()),
                            "candidate_recall_val": float(y.sum() / max(n_pos_total, 1))}
        groups = cand.group_by("u", maintain_order=True).len()["len"].to_numpy()
        return feature_matrix(cand, self.feature_groups_), y, groups

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        users = np.asarray(users)
        cand = add_features(candidates(self.retrievers_, users, split, self.n), split,
                            self.train_filter)
        X = feature_matrix(cand, self.feature_groups_).reindex(columns=self.features_)
        scored = cand.select("u", "i").with_columns(
            pl.Series("s", self.model_.predict(X, num_threads=1)))
        return top_k_per_user(scored, users, k, self.fallback_)

    def report(self) -> dict:
        """Gain importance and training diagnostics, stored in the run's results JSON."""
        gain = self.model_.booster_.feature_importance(importance_type="gain")
        return {"feature_importance_gain": dict(zip(self.features_, map(float, gain))),
                "feature_groups": list(self.feature_groups_),
                "retrievers": self.retriever_names_, "n_trees": self.model_.n_estimators, "cv_ndcg10": self.model_.cv_ndcg10_,
                "cv_ndcg10_first_tree": self.model_.cv_ndcg10_first_tree_,
                "retriever_cfg": self.retriever_cfg_, "state_filter": self.state_filter,
                "val_early_stopped": self.val_early_stopped_, **self.train_info_}


# ---------------------------------------------------------------- helpers

def available_retrievers(names: tuple[str, ...]) -> list[str]:
    from src.experiments.registry import available
    specs, missing = available(list(names))
    for why in missing.values():
        print(f"[ranker] retriever skipped: {why}")
    if not specs:
        raise RuntimeError("ranker: no retriever is importable")
    return [s.name for s in specs]


def is_sequential(name: str) -> bool:
    """SASRec-family retrievers: they select epochs on val targets unless told not to."""
    from src.experiments.registry import resolve
    from src.models.sasrec import SASRec
    return issubclass(resolve(name).cls, SASRec)


def retriever_configs(names, base: dict, per_model_cfg: dict, epochs_for) -> dict[str, dict]:
    """One cfg per retriever, used for both the val-side and the test-side fit: runner keys,
    then the standalone run's cfg, then (SASRec family) a fixed epoch count, no early stop."""
    out = {}
    for name in names:
        c = {**base, **per_model_cfg.get(name, {})}
        if is_sequential(name):
            c.update(epochs=epochs_for(name, c), early_stop=False)
        out[name] = c
    return out


def fixed_epochs(name: str, train_filter: str, cfg: dict, override: int | None,
                 results_dir: str, split_key: str | None) -> int:
    """Epoch count for a SASRec-family retriever: `override`, else the epoch the standalone
    test run chose on its own val stage (results/<name>__<filter>__test.json, same dataset
    only), else the configured max epochs."""
    if override:
        return int(override)
    path = Path(results_dir, f"{name}__{train_filter.replace(':', '-')}__test.json")
    if path.exists():
        rec = json.loads(path.read_text())
        best = (rec.get("model_report") or {}).get("best_epoch")
        if best and (split_key is None or rec.get("split_key") == split_key):
            return int(best)
    from src.models.sasrec import SASRecConfig
    return int(cfg.get("epochs", SASRecConfig.epochs))


def fit_retrievers(cfgs: dict[str, dict], split: Split, train_filter: str,
                   state_filter: str) -> dict[str, Recommender]:
    from src.experiments.registry import call_with_supported, resolve
    out = {}
    for name, cfg in cfgs.items():
        model = resolve(name).build()
        call_with_supported(model.fit, split, train_filter, state_filter=state_filter, **cfg)
        out[name] = model
    return out


def sample_users(split: Split, max_users: int, seed: int) -> np.ndarray:
    users = split.eval_users("listen_plus").to_numpy().astype(np.int64)
    if len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    return users


def feature_matrix(cand: pl.DataFrame, groups: tuple[str, ...] = ALL_GROUPS):
    """Feature columns of the selected groups (every column must map to a group)."""
    cols = [c for c in cand.columns if c not in ("u", "i") and feature_group(c) in groups]
    return cand.select(cols).to_pandas()


def train_lambdarank(X, y, groups, seed, num_threads, params, folds: int = 5,
                     max_trees: int = 600):
    """LambdaRank whose tree count is chosen by 5-fold cross-validation over users.

    Why not one held-out split with early stopping: with ~1% positives, NDCG@10 on a 20%
    holdout of a few hundred users is noisy enough that early stopping picked 2 trees on one
    synthetic run and 95 on the next. Averaging the held-out NDCG curve over 5 user folds,
    then refitting on every val user with the best tree count, removes that variance.
    Small leaves (15, >= 100 rows each) because positives are rare.
    """
    import lightgbm as lgb

    params = dict(params)
    max_trees = int(params.pop("n_estimators", max_trees))  # an explicit cap still applies
    base = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15,
            "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.8, "lambdarank_truncation_level": 20, "random_state": seed,
            "n_jobs": num_threads or -1, "verbose": -1, **params}
    fold = np.random.default_rng(seed).integers(0, folds, len(groups))
    row_fold = np.repeat(fold, groups)
    curves = []
    for f in range(folds):
        tr, va = row_fold != f, row_fold == f
        m = lgb.LGBMRanker(n_estimators=max_trees, **base)
        m.fit(X[tr], y[tr], group=groups[fold != f], eval_X=(X[va],), eval_y=(y[va],),
              eval_group=[groups[fold == f]], eval_at=[10])
        curves.append(m.evals_result_["valid_0"]["ndcg@10"])
    cv = np.mean(curves, axis=0)
    best = int(np.argmax(cv)) + 1
    model = lgb.LGBMRanker(n_estimators=best, **base)
    model.fit(X, y, group=groups)
    model.cv_ndcg10_ = float(cv[best - 1])
    model.cv_ndcg10_first_tree_ = float(cv[0])
    return model


def top_k_per_user(scored: pl.DataFrame, users: np.ndarray, k: int,
                   fallback: np.ndarray) -> np.ndarray:
    """Best k candidates per user in `users` order; popular items fill short lists."""
    ranked = (scored.sort(["u", "s"], descending=[False, True])
              .group_by("u", maintain_order=True).agg(pl.col("i").head(k)))
    lists = dict(zip(ranked["u"].to_list(), ranked["i"].to_list()))
    out = np.empty((len(users), k), dtype=np.int64)
    for r, u in enumerate(users):
        top = np.asarray(lists.get(int(u), []), dtype=np.int64)
        if len(top) < k:
            top = np.concatenate([top, fallback[~np.isin(fallback, top)][: k - len(top)]])
        out[r] = top
    return out
