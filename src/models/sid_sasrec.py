"""SASRec whose items are represented by Semantic IDs (content codes) instead of free IDs.

Following Singh et al. ("Better Generalization with Semantic IDs", RecSys 2024), the item
vector is the sum of embeddings of the item's RQ-VAE code tokens, optionally plus a free
per-item vector:
  * "sid_only":    e_i = sum_l E_l[token_l(i)]
  * "sid_plus_id": e_i = sum_l E_l[token_l(i)] + E_id[hash(i)]
The same encoder builds the input and the output item matrix, so an item with zero
training interactions still gets a vector (and a score) from the codes it shares with
similar-sounding items. The ID part is zero-initialized: it starts as "no correction" and
only moves for items that appear in training, so cold items are scored by content alone
instead of by a random vector.

Items without an audio embedding have no content: they all share one reserved code. In
"sid_only" they would all get the same vector (and tie in every top-k), so they, and only
they, get a free ID vector, randomly initialized as in ID-SASRec. In
"sid_plus_id" with an exact ID table their ID rows are randomly initialized for the same
reason.

Tokens ("ngram"):
  * "prefix" (default): level l's token is the code prefix (c_1..c_l), Singh et al.'s
    prefix-n-gram. Level-1 tokens are shared by thousands of items, deeper prefixes by few.
  * "unigram": level l's token is c_l alone. Deeper codes are then shared across unrelated
    prefixes (code 7 under prefix 3 has nothing to do with code 7 under prefix 9), which
    Singh et al. found weaker than prefix-n-grams.
The de-duplication column of the SID matrix is not used: it is an arbitrary index within a
collision group, not content, so an embedding of it would be noise shared across groups.

Everything else (data, loss, early stopping, inference, checkpoints) is SASRec's code path.
"""
from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from src.data.types import Split
from src.models.rqvae import (RQVAEConfig, code_stats, embedding_coverage, no_content_items,
                              semantic_ids, sid_stats, train_rqvae)
from src.models.sasrec import ItemEncoder, SASRec

MODES = ("sid_only", "sid_plus_id")


def sid_tokens(sids: np.ndarray, ngram: str = "prefix") -> tuple[np.ndarray, int]:
    """Map SID codes to global token ids [n_items, L] in one shared vocabulary, + its size."""
    codes, cols, offset = sids[:, :-1], [], 0
    for level in range(codes.shape[1]):
        if ngram == "unigram":
            key = codes[:, level].astype(np.int64)
        elif ngram == "prefix":
            key = np.unique(codes[:, :level + 1], axis=0, return_inverse=True)[1].ravel()
        else:
            raise ValueError(f"ngram must be 'prefix' or 'unigram', got {ngram!r}")
        cols.append(key + offset)
        offset += int(key.max()) + 1
    return np.stack(cols, 1), offset


class SIDItemEncoder(ItemEncoder):
    """Sum of per-level Semantic-ID token embeddings, plus an optional hashed ID residual,
    plus a free vector for each item in `no_content` when there is no ID table."""

    def __init__(self, tokens: np.ndarray, vocab: int, dim: int, id_buckets: int | None,
                 no_content: np.ndarray | None = None):
        super().__init__()
        self.n_items = len(tokens)
        self.register_buffer("tokens", torch.from_numpy(tokens).long(), persistent=False)
        self.sid = nn.Embedding(vocab, dim)
        nn.init.normal_(self.sid.weight, std=0.02)
        self.id_buckets = id_buckets
        self.ids = nn.Embedding(id_buckets, dim) if id_buckets else None
        nc = np.zeros(self.n_items, bool) if no_content is None else np.asarray(no_content, bool)
        self.free = None
        if self.ids is not None:
            nn.init.zeros_(self.ids.weight)
            if id_buckets == self.n_items and nc.any():
                with torch.no_grad():
                    self.ids.weight[torch.from_numpy(nc)] = torch.randn(int(nc.sum()), dim) * 0.02
        elif nc.any():
            rows = np.where(nc, np.cumsum(nc) - 1, -1)
            self.register_buffer("free_row", torch.from_numpy(rows).long(), persistent=False)
            self.free = nn.Embedding(int(nc.sum()), dim)
            nn.init.normal_(self.free.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        e = self.sid(self.tokens[idx]).sum(-2)
        if self.free is not None:
            r = self.free_row[idx]
            e = e + self.free(r.clamp_min(0)) * (r >= 0).unsqueeze(-1).to(e.dtype)
        if self.ids is None:
            return e
        bucket = idx if self.id_buckets == self.n_items else (idx * 2654435761) % self.id_buckets
        return e + self.ids(bucket)


def load_sids(data_root: str, split: Split, rqvae: dict | None = None
              ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train an RQ-VAE on the split's item embeddings -> (SID matrix [n_items, L+1],
    has_emb [n_items], stats)."""
    emb, has = aligned_embeddings(data_root, split)
    model = train_rqvae(emb[has], RQVAEConfig(**(rqvae or {})))
    sids = semantic_ids(model, emb, has)
    return sids, has, sid_stats(model, emb, has, sids)


def aligned_embeddings(data_root: str, split: Split) -> tuple[np.ndarray, np.ndarray]:
    from src.data.load import align_embeddings, load_embeddings

    raw_ids, matrix, _ = load_embeddings(data_root)
    return align_embeddings(split.item_index, raw_ids, matrix)


def stats_path(sid_path: str) -> Path:
    """Tokenizer stats live next to the cached SIDs, so a reused cache still reports them."""
    return Path(sid_path).with_suffix(".stats.json")


def cached_sids(sid_path: str, split: Split, data_root: str | None
                ) -> tuple[np.ndarray, np.ndarray, dict]:
    """(sids, has_emb, stats) from a sid_path cache. has_emb comes from the reserved code
    recorded in the stats file, else from the embeddings file, else from the codes alone;
    stats without the RQ-VAE lack only recon_mse."""
    sids = np.load(sid_path)
    meta = json.loads(stats_path(sid_path).read_text()) if stats_path(sid_path).exists() else {}
    if "codebook_size" in meta:
        has = ~no_content_items(sids, meta["codebook_size"])
    elif data_root is not None and Path(data_root, "embeddings.parquet").exists():
        has = aligned_embeddings(data_root, split)[1]
    else:
        has = ~no_content_items(sids)
    K = meta.get("codebook_size", int(sids[has, :-1].max()) + 1 if has.any() else 1)
    return sids, has, {**code_stats(sids, has, K), **meta}


class SIDSASRec(SASRec):
    """SASRec with Semantic-ID item representations (see module docstring)."""
    name = "sid_sasrec"

    def __init__(self, sids: np.ndarray | None = None, mode: str = "sid_plus_id",
                 ngram: str = "prefix", id_buckets: int | None = None,
                 has_emb: np.ndarray | None = None, **cfg):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        super().__init__(**cfg)
        self.sids, self.mode, self.ngram, self.id_buckets = sids, mode, ngram, id_buckets
        self.has_emb = has_emb
        self.sid_report: dict = {}

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            val_split: Split | None = None, data_root: str | None = None,
            rqvae: dict | None = None, sid_path: str | None = None, **cfg) -> "SIDSASRec":
        """Needs SIDs: given at construction, cached at sid_path (.npy), or trained from
        data_root/embeddings.parquet with RQ-VAE config `rqvae` (then saved to sid_path,
        with its stats next to it)."""
        if self.sids is None and sid_path and Path(sid_path).exists():
            self.sids, self.has_emb, self.sid_report = cached_sids(sid_path, split, data_root)
        if self.sids is None:
            if data_root is None:
                raise ValueError("SIDSASRec needs sids, sid_path or data_root")
            self.sids, self.has_emb, self.sid_report = load_sids(data_root, split, rqvae)
            if sid_path:
                np.save(sid_path, self.sids)
                stats_path(sid_path).write_text(json.dumps(self.sid_report, indent=1))
        if len(self.sids) != split.n_items:
            raise ValueError(f"sids cover {len(self.sids)} items, split has {split.n_items}")
        if self.has_emb is None:
            self.has_emb = ~no_content_items(self.sids)
        if not self.sid_report:
            self.sid_report = code_stats(self.sids, self.has_emb,
                                         int(self.sids[self.has_emb, :-1].max()) + 1)
        self.sid_report = {**self.sid_report, **self.target_coverage(split)}
        return super().fit(split, train_filter, state_filter, val_split=val_split, **cfg)

    def target_coverage(self, split: Split) -> dict:
        """Embedding coverage of the fitted split's Listen+ eval-window targets (for a test
        fit, the test day): a reporting number, never used in training."""
        t = split.targets.filter(pl.col("target_type") == "listen_plus")["i"].to_numpy()
        cov = embedding_coverage(self.has_emb, t)
        return {k: v for k, v in cov.items() if k != "coverage_catalog"} | {
            "coverage_target_split": split.mode}

    def _item_encoder(self, n_items: int) -> ItemEncoder:
        tokens, vocab = sid_tokens(self.sids, self.ngram)
        buckets = (self.id_buckets or n_items) if self.mode == "sid_plus_id" else None
        no_content = (no_content_items(self.sids) if self.has_emb is None  # old checkpoints
                      else ~self.has_emb)
        return SIDItemEncoder(tokens, vocab, self.cfg.dim, buckets, no_content)

    def _init_kwargs(self) -> dict:
        return {"sids": self.sids, "mode": self.mode, "ngram": self.ngram,
                "id_buckets": self.id_buckets, "has_emb": self.has_emb}

    def report(self) -> dict:
        return {**super().report(), "mode": self.mode, "ngram": self.ngram,
                "sid_stats": self.sid_report}


class SIDOnlySASRec(SIDSASRec):
    """Registry entry for the content-only variant, so its results get their own file stem."""
    name = "sid_only_sasrec"

    def __init__(self, sids: np.ndarray | None = None, mode: str = "sid_only", **kw):
        super().__init__(sids=sids, mode=mode, **kw)
