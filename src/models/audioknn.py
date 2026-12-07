"""AudioKNN: content-based nearest neighbours on Yambda's audio embeddings (course: side
information, "content and structure").

    p_u      = normalize( sum_e w_e x_{i_e} / sum_e w_e ),  e over u's last `max_history`
               Listen+ plays of embedded tracks, w_e = 0.5^(age_e / half_life)
    score_uj = <p_u, x_j> + pop_blend * z_j,  z = standardized log1p(DecayPop)

x_j is the track's `normalized_embed` (unit L2), so <p_u, x_j> is a cosine in [-1, 1].

Why this row exists in the representation comparison: every other model (ItemKNN, iALS/BPR,
SASRec, even SID+ID) describes an item by who played it, so a track nobody has played has
no usable vector. Here an item is only its audio, so a track with zero train plays is
scored like any other. That isolates what the content representation alone carries.

There are no learned parameters. The profile comes from user_state(state_filter);
train_filter only reaches the model through the DecayPop term, i.e. only when
pop_blend > 0 (and in the fallback for users with no embedded plays). With pop_blend=0 the
"all", "organic" and "random_matched" runs are identical by construction.

Cost (U users, I items, d dims): profiles O(sum_u min(|H_u|, max_history) * d); scoring
O(U * I * d) as dense chunks of SCORE_BUDGET floats, ~2 GiB peak on CPU at 934K items.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

from src.data.load import align_embeddings, load_embeddings
from src.data.types import Split
from src.models.base import Recommender, check_cfg, filter_train, topk_from_scores, user_state
from src.models.pop import DecayPop, decayed_weights, ranking

# Floats per score chunk: 2^27 * 4 B = 512 MiB. topk_from_scores adds a negated copy (4 B)
# and argpartition's int64 index array (8 B), so CPU peak is ~2 GiB, inside 8 GB RAM.
# At 934K items that is 143 users per chunk.
SCORE_BUDGET = 2 ** 27


def recent_embedded_plays(state: pl.DataFrame, has_emb: np.ndarray,
                          max_history: int) -> pl.DataFrame:
    """Each user's last `max_history` Listen+ plays of tracks that have an embedding.

    The mask is applied before the cap so a user's profile always uses up to max_history
    usable plays; unembedded plays would only add zero vectors. Repeat plays stay as
    separate rows: re-listening a track is evidence of taste and should weigh more.
    """
    embedded = state.filter(pl.Series(has_emb[state.get_column("i").to_numpy()]))
    return (embedded.with_columns(pl.col("ts").rank("ordinal", descending=True).over("u")
                                  .alias("_r"))
            .filter(pl.col("_r") <= max_history).drop("_r"))


def user_profiles(plays: pl.DataFrame, E: np.ndarray, half_life_hours: float,
                  n_users: int) -> np.ndarray:
    """Unit-norm recency-weighted mean embedding per user; zero rows for empty histories.

    Unit norm makes <p_u, x_j> a cosine, so its scale is the same for every user and the
    pop_blend term means the same thing for a heavy and a light listener.
    """
    w = decayed_weights(plays.with_columns(pl.lit(1.0).alias("weight")), half_life_hours,
                        per_user=True)
    W = sp.csr_matrix((w.astype(np.float32), (plays.get_column("u").to_numpy(),
                                              plays.get_column("i").to_numpy())),
                      shape=(n_users, E.shape[0]))
    P = np.asarray(W @ E, dtype=np.float32)   # the 1/sum(w) of the mean cancels in normalize
    norms = np.linalg.norm(P, axis=1, keepdims=True)
    return np.divide(P, norms, out=np.zeros_like(P), where=norms > 0)


def standardized_log_pop(scores: np.ndarray) -> np.ndarray:
    """(log1p(pop) - mean) / std over the catalog: puts popularity on the cosine's O(1) scale."""
    z = np.log1p(scores)
    sd = z.std()
    return ((z - z.mean()) / sd if sd > 0 else np.zeros_like(z)).astype(np.float32)


class AudioKNN(Recommender):
    """Cosine between a user's recent audio profile and every track's audio embedding."""
    name = "audioknn"

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            data_root: str | None = None, half_life_hours: float = 72.0,
            max_history: int = 200, pop_blend: float = 0.0,
            pop_half_life_hours: float = 24.0, seed: int = 0, num_threads: int = 0,
            **cfg) -> "AudioKNN":
        """Embeddings from data_root/embeddings.parquet; profiles from user_state; the
        DecayPop term (pop_blend > 0, empty-profile fallback) from filter_train."""
        check_cfg(self.name, cfg, ["data_root", "half_life_hours", "max_history", "pop_blend",
                                   "pop_half_life_hours", "seed", "num_threads"])
        if data_root is None:
            raise ValueError("AudioKNN needs data_root (the folder with embeddings.parquet)")
        raw_ids, matrix, self.dim_ = load_embeddings(data_root)
        self.E_, self.has_emb_ = align_embeddings(split.item_index, raw_ids, matrix)
        state = user_state(split, state_filter, seed)
        plays = recent_embedded_plays(state, self.has_emb_, max_history)
        self.P_ = user_profiles(plays, self.E_, half_life_hours, split.n_users)
        self.empty_ = ~self.P_.any(axis=1)
        self.pop_ = DecayPop().fit(split, train_filter, half_life_hours=pop_half_life_hours,
                                   seed=seed)
        self.pop_blend, self.num_threads = pop_blend, num_threads
        self.bias_ = self.item_bias()
        self.state_users_ = np.unique(state.get_column("u").to_numpy())
        self.train_size_ = filter_train(split, train_filter, seed).height
        self._dev = None
        return self

    def item_bias(self) -> np.ndarray:
        """Per-item additive term: pop_blend * z, or -inf for unembedded items when
        pop_blend = 0 (a zero vector scores 0, which would beat every negative cosine)."""
        if self.pop_blend > 0:
            return self.pop_blend * standardized_log_pop(self.pop_.scores_)
        return np.where(self.has_emb_, 0.0, -np.inf).astype(np.float32)

    def device_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """E^T and the bias on the scoring device, moved once and reused across calls."""
        if self._dev is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._dev = (torch.from_numpy(self.E_).to(dev).T.contiguous(),
                         torch.from_numpy(self.bias_).to(dev))
        return self._dev

    def score_users(self, users: np.ndarray) -> torch.Tensor:
        """Dense [len(users), n_items] scores on the scoring device (one chunk's worth)."""
        Et, bias = self.device_tensors()
        P = torch.from_numpy(self.P_[np.asarray(users)]).to(Et.device)
        return P @ Et + bias

    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        """Full-catalog top-k in user chunks of SCORE_BUDGET floats. Users with no embedded
        play have nothing to compare against and get the DecayPop list."""
        users = np.asarray(users, dtype=np.int64)
        out = np.tile(ranking(self.pop_.scores_, k), (len(users), 1))
        rows = np.flatnonzero(~self.empty_[users])
        step = max(1, SCORE_BUDGET // split.n_items)
        old = torch.get_num_threads()
        if self.num_threads > 0:
            torch.set_num_threads(self.num_threads)
        try:
            for s in range(0, len(rows), step):
                r = rows[s:s + step]
                out[r] = self.topk(self.score_users(users[r]), k)
        finally:
            torch.set_num_threads(old)
        return out

    @staticmethod
    def topk(scores: torch.Tensor, k: int) -> np.ndarray:
        """torch.topk on GPU (no 0.5 GiB copy back to host); the shared argpartition on CPU."""
        if scores.is_cuda:
            return torch.topk(scores, min(k, scores.shape[1]), dim=1).indices.cpu().numpy()
        return topk_from_scores(scores.numpy(), k)

    def report(self) -> dict:
        """How much of the catalog and of the users the audio representation can reach."""
        return {"embedding_dim": int(self.dim_),
                "catalog_coverage": float(self.has_emb_.mean()),
                "empty_history_share": float(self.empty_[self.state_users_].mean()),
                "pop_blend": float(self.pop_blend)}
