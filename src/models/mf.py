"""Matrix factorization for implicit feedback, via the `implicit` library (0.7.x).

  iALS (Hu, Koren, Volinsky 2008): weighted least squares on the full user x item matrix,
       preference p_ui = 1[r_ui > 0], confidence c_ui = 1 + alpha * r_ui. Here r_ui is the
       weighted Listen+ play count, so "weighted:<w>" changes confidence directly.
  BPR  (Rendle et al. 2009): pairwise ranking loss, sample (u, i+, j-) and push i+ above j-.
       It only sees which cells are positive, so weights act through Bernoulli thinning.

Course mapping: latent-factor models (the gamma_u . gamma_i term of the rating model) moved
to one-class / implicit feedback. Both use the GPU when implicit was built with CUDA.

train_filter vs state_filter: item factors are learned on the filtered matrix; user factors
are then re-solved with item factors frozen, on the user's state row (default: all Listen+).
The re-solve runs in EVERY condition, so "all" and "organic" go through the same estimator:
  iALS  exact ALS user step (implicit's recalculate_user). On synth it moves all/all
        NDCG@10 by +0.0002: implicit's fit ends on an item step, so users are one step stale.
  BPR   implicit has no BPR fold-in. `bpr_fold_in` solves a ridge regression of the user
        vector onto BPR's item factors and biases (positives = state cells, confidence
        1 + fold_in_alpha; all other items target 0). User-only BPR SGD was tried first and
        lowered NDCG@10 at every step count (0.0563 -> 0.0522 after 2000 steps on synth).
        user_solve="native" keeps implicit's SGD user factors (paper-style BPR); it is
        refused when state_filter != train_filter, since those factors never saw the state.
"""
from __future__ import annotations

import implicit.als
import implicit.bpr
import implicit.gpu
import numpy as np
import polars as pl
import scipy.sparse as sp

from src.data.types import Split
from src.models.base import Recommender, check_cfg, filter_train, user_state
from src.models.pop import user_item_matrix


def weighted_counts(split: Split, train_filter: str,
                    seed: int = 0) -> tuple[pl.DataFrame, sp.csr_matrix]:
    """Filtered Listen+ events and the user x item matrix of summed event weights."""
    lp = filter_train(split, train_filter, seed)
    return lp, user_item_matrix(lp, lp.get_column("weight").to_numpy(), split)


def state_counts(split: Split, state_filter: str, seed: int = 0) -> sp.csr_matrix:
    """User x item play counts of the inference state (unit weight per event)."""
    state = user_state(split, state_filter, seed)
    return user_item_matrix(state, np.ones(state.height), split)


def cpu_model(model):
    """implicit's CPU twin of a GPU model: user-factor surgery below works on numpy."""
    return model.to_cpu() if implicit.gpu.HAS_CUDA and hasattr(model, "to_cpu") else model


class _ImplicitMF(Recommender):
    """Shared recommend(): implicit's batched top-k, which runs on GPU when available.

    Seen items are kept (filter_already_liked_items=False): re-listens are most of the targets.
    """
    chunk_users = 2048

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        users = np.asarray(users)
        out = [self.model_.recommend(users[s:s + self.chunk_users], None, N=k,
                                     filter_already_liked_items=False)[0]
               for s in range(0, len(users), self.chunk_users)]
        return np.vstack(out).astype(np.int64) if out else np.empty((0, k), dtype=np.int64)


IALS_KEYS = ["factors", "regularization", "alpha", "iterations", "log_counts", "seed",
             "num_threads"]


class IALS(_ImplicitMF):
    """Implicit ALS. log_counts=True feeds log1p(count): Hu et al.'s log-confidence variant,
    which stops tracks replayed 500 times from swamping the loss."""
    name = "ials"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            factors: int = 64, regularization: float = 0.05, alpha: float = 5.0,
            iterations: int = 15, log_counts: bool = True, seed: int = 0,
            num_threads: int = 0, **cfg) -> "IALS":
        check_cfg(self.name, cfg, IALS_KEYS)
        lp, R = weighted_counts(split, train_filter, seed)
        self.model_ = implicit.als.AlternatingLeastSquares(
            factors=factors, regularization=regularization, alpha=alpha,
            iterations=iterations, random_state=seed, num_threads=num_threads,
            use_gpu=implicit.gpu.HAS_CUDA)
        self.model_.fit(self._confidence(R, log_counts), show_progress=False)
        S = self._confidence(state_counts(split, state_filter, seed), log_counts)
        self.model_ = cpu_model(self.model_)
        self.model_.user_factors = self.model_.recalculate_user(np.arange(split.n_users), S)
        self.model_._user_norms = None
        self.train_size_ = lp.height
        return self

    @staticmethod
    def _confidence(R: sp.csr_matrix, log_counts: bool) -> sp.csr_matrix:
        """r_ui -> log1p(r_ui) if asked; weight-0 cells ("weighted:0") are not positives."""
        R = R.astype(np.float32)
        if log_counts:
            R.data = np.log1p(R.data)
        R.eliminate_zeros()
        return R


def thin_by_weight(R: sp.csr_matrix, n_events: sp.csr_matrix, seed: int) -> sp.csr_matrix:
    """Binary positives, each (u, i) kept with probability min(1, mean event weight).

    Why: BPR samples positives uniformly from the stored cells, so a weight can only enter
    as a change in how often a cell exists. With w < 1, a cell made only of recommended
    plays survives with probability w, so in expectation it gets w times the gradient
    steps. w >= 1 has no effect (BPR cannot upweight a cell without changing the sampler).
    So for BPR this is data deletion, not reweighting.
    """
    rng = np.random.default_rng(seed)
    keep_p = np.minimum(1.0, R.data / n_events.data)
    B = R.copy()
    B.data = (rng.random(len(keep_p)) < keep_p).astype(np.float32)
    B.eliminate_zeros()
    return B


def bpr_fold_in(V: np.ndarray, S: sp.csr_matrix, alpha: float, reg: float = 1.0) -> np.ndarray:
    """User factors from frozen BPR item factors V = [Q | b] (implicit keeps the item bias in
    the last column and a constant 1 in the user's last column).

    Per user: min_u sum_j c_j (p_j - b_j - u.q_j)^2 + reg |u|^2 with p_j = 1, c_j = 1 + alpha
    on the state's items, p_j = 0, c_j = 1 elsewhere. The all-items part is shared, so each
    user costs one d x d solve over |I_u| rows (the ALS user step). Empty rows get u = 0:
    item bias only, a popularity-like ranking.
    """
    Q, bias = V[:, :-1].astype(np.float64), V[:, -1].astype(np.float64)
    G = Q.T @ Q + reg * np.eye(Q.shape[1])
    rhs0 = -Q.T @ bias
    U = np.zeros((S.shape[0], V.shape[1]), dtype=np.float32)
    U[:, -1] = 1.0
    for u in np.flatnonzero(np.diff(S.indptr)):
        it = S.indices[S.indptr[u]:S.indptr[u + 1]]
        Qi, bi = Q[it], bias[it]
        U[u, :-1] = np.linalg.solve(G + alpha * Qi.T @ Qi,
                                    rhs0 + Qi.T @ ((1 + alpha) * (1 - bi) + bi))
    return U


BPR_KEYS = ["factors", "learning_rate", "regularization", "iterations", "user_solve",
            "fold_in_alpha", "seed", "num_threads"]


class BPR(_ImplicitMF):
    """Bayesian Personalized Ranking with implicit's sampler. Seeded runs are bitwise
    reproducible only with num_threads=1 (multi-threaded SGD is Hogwild)."""
    name = "bpr"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            factors: int = 64, learning_rate: float = 0.01, regularization: float = 0.01,
            iterations: int = 100, user_solve: str = "ridge", fold_in_alpha: float = 1.0,
            seed: int = 0, num_threads: int = 0, **cfg) -> "BPR":
        check_cfg(self.name, cfg, BPR_KEYS)
        if user_solve not in ("ridge", "native"):
            raise ValueError(f"user_solve must be 'ridge' or 'native', got {user_solve!r}")
        if user_solve == "native" and state_filter != train_filter:
            raise ValueError("user_solve='native' cannot condition on a state other than the "
                             "training data; use user_solve='ridge'")
        lp, R = weighted_counts(split, train_filter, seed)
        n_events = user_item_matrix(lp, np.ones(lp.height), split)
        self.model_ = implicit.bpr.BayesianPersonalizedRanking(
            factors=factors, learning_rate=learning_rate, regularization=regularization,
            iterations=iterations, random_state=seed, num_threads=num_threads,
            use_gpu=implicit.gpu.HAS_CUDA)
        self.model_.fit(thin_by_weight(R, n_events, seed), show_progress=False)
        if user_solve == "ridge":
            S = state_counts(split, state_filter, seed)
            S.data[:] = 1.0  # BPR's view of a cell: positive or not
            self.model_ = cpu_model(self.model_)
            self.model_.user_factors = bpr_fold_in(self.model_.item_factors, S, fold_in_alpha)
            self.model_._user_norms = None
        self.train_size_ = lp.height
        return self
