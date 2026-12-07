"""RQ-VAE item tokenizer: audio embedding -> L coarse-to-fine codes (a Semantic ID).

Follows TIGER (Rajput et al., NeurIPS 2023): an MLP encoder maps an item's content
embedding to a latent z, L residual codebooks quantize it (level l quantizes what levels
< l left over), and an MLP decoder reconstructs the input from the summed codes. Items with
similar audio share code prefixes, which is what lets a ranking model built on these codes
(src/models/sid_sasrec.py) score items it never saw in training.

Choices and why:
  * k-means init of every codebook on the residuals of a sample: random init leaves most
    codes dead from step 1 (TIGER and Zeghidour et al., SoundStream 2021, both do this).
  * dead-code reset after each epoch (as in SoundStream): unused codes jump to random current
    residuals instead of staying dead for the rest of training.
  * straight-through estimator: the decoder sees z + sg(z_q - z), so reconstruction
    gradients reach the encoder although argmin has no gradient.
  * loss = ||x - x_hat||^2 + sum_l ||sg(r_l) - e_l||^2 + beta ||r_l - sg(e_l)||^2 (beta = 0.25,
    as in TIGER and VQ-VAE).
  * an extra last column de-duplicates collisions (TIGER appends it so every item has a
    unique ID); items without an embedding all get the reserved code K at every level.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RQVAEConfig:
    levels: int = 3
    codebook_size: int = 256
    latent_dim: int = 32
    hidden: tuple[int, ...] = (256, 128)
    beta: float = 0.25
    lr: float = 1e-3
    batch_size: int = 2048
    epochs: int = 50
    kmeans_iters: int = 25
    kmeans_sample: int = 50_000
    seed: int = 0
    device: str | None = None


def mlp(sizes: list[int]) -> nn.Sequential:
    """Linear-ReLU stack without an activation after the last layer."""
    layers: list[nn.Module] = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def kmeans(x: torch.Tensor, k: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    """Lloyd's k-means; empty clusters keep their previous centroid."""
    if len(x) < k:
        raise ValueError(f"k-means needs >= {k} points, got {len(x)}")
    c = x[torch.randperm(len(x), generator=gen, device="cpu")[:k].to(x.device)].clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(1)
        sums = torch.zeros_like(c).index_add_(0, a, x)
        cnt = torch.bincount(a, minlength=k).unsqueeze(1)
        c = torch.where(cnt > 0, sums / cnt.clamp_min(1), c)
    return c


class RQVAE(nn.Module):
    def __init__(self, in_dim: int, cfg: RQVAEConfig = RQVAEConfig()):
        super().__init__()
        self.cfg = cfg
        self.encoder = mlp([in_dim, *cfg.hidden, cfg.latent_dim])
        self.decoder = mlp([cfg.latent_dim, *reversed(cfg.hidden), in_dim])
        self.codebooks = nn.Parameter(torch.zeros(cfg.levels, cfg.codebook_size, cfg.latent_dim))

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list]:
        """Residual quantization -> (codes [N, L], z_q [N, e], codebook+commit loss, residuals)."""
        r, zq, loss, codes, residuals = z, torch.zeros_like(z), z.new_zeros(()), [], []
        for C in self.codebooks:
            c = torch.cdist(r, C).argmin(1)
            e = C[c]
            loss = loss + ((r.detach() - e) ** 2).sum(-1).mean() \
                + self.cfg.beta * ((r - e.detach()) ** 2).sum(-1).mean()
            residuals.append(r.detach())
            zq, r = zq + e, r - e.detach()
            codes.append(c)
        return torch.stack(codes, 1), zq, loss, residuals

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list]:
        """(reconstruction loss, quantization loss, codes, residuals) for a batch."""
        z = self.encoder(x)
        codes, zq, q_loss, residuals = self.quantize(z)
        x_hat = self.decoder(z + (zq - z).detach())  # straight-through estimator
        return ((x - x_hat) ** 2).sum(-1).mean(), q_loss, codes, residuals

    @torch.no_grad()
    def init_codebooks(self, x: torch.Tensor, gen: torch.Generator) -> None:
        """k-means on each level's residuals, level by level, from the untrained encoder."""
        r = self.encoder(x)
        for level in range(self.cfg.levels):
            self.codebooks[level] = kmeans(r, self.cfg.codebook_size, self.cfg.kmeans_iters, gen)
            r = r - self.codebooks[level][torch.cdist(r, self.codebooks[level]).argmin(1)]

    @torch.no_grad()
    def reset_dead_codes(self, usage: torch.Tensor, residuals: list, gen: torch.Generator) -> None:
        """Move codes unused in the last epoch onto random residuals of the last batch."""
        for level, r in enumerate(residuals):
            dead = torch.nonzero(usage[level] == 0).squeeze(1)
            if len(dead):
                pick = torch.randint(len(r), (len(dead),), generator=gen).to(r.device)
                self.codebooks[level, dead] = r[pick]

    @torch.no_grad()
    def encode(self, x: np.ndarray, batch: int = 65_536) -> np.ndarray:
        """int32 codes [N, L] for embeddings [N, D]."""
        dev = self.codebooks.device
        out = [self.quantize(self.encoder(torch.from_numpy(x[s:s + batch]).to(dev)))[0]
               for s in range(0, len(x), batch)]
        return torch.cat(out).cpu().numpy().astype(np.int32)

    @torch.no_grad()
    def reconstruction_loss(self, x: np.ndarray, batch: int = 65_536) -> float:
        """Mean squared reconstruction error per item (for unit vectors: 2 - 2 cos if |x_hat|=1)."""
        dev = self.codebooks.device
        tot = sum(self(torch.from_numpy(x[s:s + batch]).to(dev))[0].item() * len(x[s:s + batch])
                  for s in range(0, len(x), batch))
        return tot / len(x)


def train_rqvae(x: np.ndarray, cfg: RQVAEConfig = RQVAEConfig(), log: bool = False) -> RQVAE:
    """Fit an RQ-VAE on embeddings [N, D] (float32). Uses CUDA when available."""
    dev = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
    model = RQVAE(x.shape[1], cfg).to(dev)
    sample = torch.randperm(len(xt), generator=gen)[:cfg.kmeans_sample].to(dev)
    model.init_codebooks(xt[sample], gen)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    for epoch in range(cfg.epochs):
        usage = torch.zeros(cfg.levels, cfg.codebook_size, device=dev)
        for idx in torch.randperm(len(xt), generator=gen).to(dev).split(cfg.batch_size):
            recon, q_loss, codes, residuals = model(xt[idx])
            opt.zero_grad(set_to_none=True)
            (recon + q_loss).backward()
            opt.step()
            for level in range(cfg.levels):
                usage[level] += torch.bincount(codes[:, level], minlength=cfg.codebook_size)
        if epoch < cfg.epochs - 1:
            model.reset_dead_codes(usage, residuals, gen)
        if log:
            print(f"rqvae epoch {epoch + 1}: recon {recon.item():.4f} quant {q_loss.item():.4f}")
    return model.eval()


def dedup_column(codes: np.ndarray) -> np.ndarray:
    """Rank of each item among items with the same code tuple (0 for the first)."""
    _, inv = np.unique(codes, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    sizes = np.diff(np.r_[starts, len(inv)])
    rank = np.empty(len(inv), dtype=np.int32)
    rank[order] = np.arange(len(inv)) - np.repeat(starts, sizes)
    return rank


def semantic_ids(model: RQVAE, emb: np.ndarray, has_emb: np.ndarray) -> np.ndarray:
    """int32 SID matrix [n_items, L+1]: L codes then a collision index.

    Items without an embedding get the reserved code K (= codebook_size) at every level, so
    they share one content token and differ only by the collision index.
    """
    L, K = model.cfg.levels, model.cfg.codebook_size
    codes = np.full((len(emb), L), K, dtype=np.int32)
    codes[has_emb] = model.encode(emb[has_emb])
    return np.hstack([codes, dedup_column(codes)[:, None]])


def code_stats(sids: np.ndarray, has_emb: np.ndarray, codebook_size: int) -> dict:
    """Tokenizer numbers that need only the SID matrix (so a cached sid_path can report them)."""
    codes = sids[has_emb, :-1]
    levels = []
    for level in range(codes.shape[1]):
        p = np.bincount(codes[:, level], minlength=codebook_size) / max(len(codes), 1)
        nz = p[p > 0]
        levels.append({"usage": float((p > 0).mean()),
                       "perplexity": float(np.exp(-(nz * np.log(nz)).sum()))})
    n_unique = len(np.unique(codes, axis=0))
    return {
        "n_items": int(len(sids)), "n_with_embedding": int(has_emb.sum()),
        "codebook_size": int(codebook_size), **embedding_coverage(has_emb),
        "levels": levels,
        "collision_rate": 1.0 - n_unique / max(len(codes), 1),  # share not uniquely coded
        "max_items_per_sid": int(sids[has_emb, -1].max()) + 1 if has_emb.any() else 0,
    }


def sid_stats(model: RQVAE, emb: np.ndarray, has_emb: np.ndarray, sids: np.ndarray) -> dict:
    """Numbers for the Semantic-ID slide, over items that have an embedding."""
    return {**code_stats(sids, has_emb, model.cfg.codebook_size),
            "recon_mse": model.reconstruction_loss(emb[has_emb])}


def embedding_coverage(has_emb: np.ndarray, target_items: np.ndarray | None = None) -> dict:
    """Share of the catalog with an audio embedding and, given eval-window target items
    (one entry per target row), the share of distinct target items and of target rows.

    Why: SID models can only generalize through content, so every SID-vs-ID comparison
    depends on how many targets have content at all."""
    out = {"coverage_catalog": float(has_emb.mean()) if len(has_emb) else 0.0}
    if target_items is not None and len(target_items):
        t = np.asarray(target_items, dtype=np.int64)
        out["coverage_target_items"] = float(has_emb[np.unique(t)].mean())
        out["coverage_target_rows"] = float(has_emb[t].mean())
    return out


def no_content_items(sids: np.ndarray, codebook_size: int | None = None) -> np.ndarray:
    """Items without an embedding: semantic_ids gives them the reserved code K at every level.

    With K unknown (an old cache without stats), the largest code is taken as K: exact
    whenever some item lacks an embedding, and otherwise matches only an item whose real
    code is K-1 at every level.
    """
    codes = sids[:, :-1]
    K = codes.max() if codebook_size is None else codebook_size
    return (codes == K).all(1)
