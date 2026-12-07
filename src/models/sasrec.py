"""SASRec (Kang & McAuley, ICDM 2018) for full-catalog ranking on Yambda.

Model: causal self-attention over a user's Listen+ sequence, learned absolute positions,
pre-LayerNorm blocks, and an item table shared between input and output (as in the paper).
The hidden state at position t scores every item as the next Listen+ via a dot product.

Loss: sampled softmax with logQ correction, not the paper's binary cross-entropy.
  * The original SASRec scores each target against ONE random negative with BCE. That was
    fine for its benchmarks (and their sampled 100-negative evaluation), but Yambda is
    evaluated over the full ~0.9M-item catalog, where one easy uniform negative per target
    teaches the model almost nothing about the popular items it must rank below the target.
    Later work (Klenitskiy & Vasilev, RecSys 2023; Petrov & Macdonald, gSASRec, RecSys 2023)
    shows SASRec's full-catalog accuracy rises sharply with a softmax over many negatives.
  * A full softmax over 0.9M items costs B*T*|I|*d per step (25.6K positions x 0.9M x 64 is
    ~3 TFLOP forward and a 46 GB logit tensor in bf16), so we sample candidates instead: K_b in-batch
    targets (popular items, i.e. hard negatives) plus K_u uniform items (so tail and
    never-seen items also get pushed down).
  * Sampling by popularity biases the softmax toward suppressing popular items. Subtracting
    log Q(j), the log expected count of item j in the candidate set, from every logit
    (Bengio & Senecal 2008; Yi et al., RecSys 2019) makes the sampled loss a consistent
    estimate of the full softmax. Candidates equal to the row's target are masked out.

Training unit: each user's whole filtered Listen+ sequence, cut into non-overlapping windows
of max_len+1 items, so every train event is a target exactly once per epoch (heavy Yambda
users have thousands of Listen+ events; one window per user would discard most of them).

Training data vs user state: parameters are learned from filter_train(split, train_filter);
the sequence the model conditions on at recommend time is user_state(split, state_filter),
all train Listen+ by default. An organic-trained model therefore still sees the user's
rec-driven plays when it recommends (deleting them would confound what the model
learned with what it was allowed to look at).

Early stopping: on a mode="val" split, the model is scored on its own validation targets
(Listen+ NDCG@10) after every epoch. Given a test split plus `val_split`, fit first finds
the best epoch count on the val split, then retrains on the test split for that many epochs:
early stopping on val targets while training on the test split would leak, because the
test split's training data contains the validation day. `early_stop=False` trains a fixed
`epochs` on any split with no selection (the ranker's val-side retriever needs this: its
LambdaRank labels are the val targets).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.types import Split
from src.eval.metrics import evaluate
from src.models.base import Recommender, filter_train, user_state


@dataclass
class SASRecConfig:
    """Hyperparameters. Defaults are the GPU starting point for Yambda-50M."""
    max_len: int = 200          # history length the model attends over
    dim: int = 64
    n_layers: int = 2
    n_heads: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128       # windows per step
    epochs: int = 30            # upper bound; early stopping usually ends sooner
    patience: int = 3           # epochs without val improvement before stopping
    n_inbatch_neg: int = 4096   # negatives drawn from the batch's targets (popularity-shaped)
    n_uniform_neg: int = 4096   # negatives drawn uniformly from the catalog
    val_users: int | None = 5000  # subsample of val users for the per-epoch NDCG check
    early_stop: bool = True     # False: train exactly `epochs`, never select on val targets
    rec_chunk: int = 256        # users scored per GPU pass
    seed: int = 0
    device: str | None = None   # None: cuda if available


# ---------------------------------------------------------------- sequences

@dataclass
class Sequences:
    """Per-user time-ordered Listen+ items in CSR form: user u owns items[offsets[u]:offsets[u+1]]."""
    items: np.ndarray    # int64 [n_events]
    weights: np.ndarray  # float32 [n_events], loss weight of each event as a target
    offsets: np.ndarray  # int64 [n_users + 1]


def to_sequences(lp: pl.DataFrame, n_users: int) -> Sequences:
    """CSR sequences from a Listen+ frame (u, i, ts[, weight]); missing weights are 1."""
    lp = lp.sort(["u", "ts"], maintain_order=True)
    u = lp["u"].to_numpy()
    w = (lp["weight"].to_numpy() if "weight" in lp.columns else np.ones(lp.height))
    return Sequences(items=lp["i"].to_numpy().astype(np.int64), weights=w.astype(np.float32),
                     offsets=np.searchsorted(u, np.arange(n_users + 1)).astype(np.int64))


def build_sequences(split: Split, train_filter: str, seed: int = 0) -> Sequences:
    """Training sequences for one training-data condition (weights from filter_train)."""
    return to_sequences(filter_train(split, train_filter, seed), split.n_users)


def make_windows(seqs: Sequences, max_len: int) -> np.ndarray:
    """[n_windows, 2] (start, end) slices of max_len+1 items, cut back from each user's end.

    Consecutive windows overlap by one item, the last input of one window being the first
    target of the next, so each event is a target exactly once.
    """
    spans = []
    for lo, hi in zip(seqs.offsets[:-1], seqs.offsets[1:]):
        spans += [(max(lo, end - max_len - 1), end) for end in range(hi, lo + 1, -max_len)]
    return np.asarray(spans, dtype=np.int64).reshape(-1, 2)


def gather_windows(seqs: Sequences, spans: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Right-padded [n, width] item matrix and validity mask for (start, end) spans.

    Right padding plus a causal mask means real positions never attend to padding, so no
    key-padding mask is needed (and no all-masked rows that turn softmax into NaN).
    """
    idx = spans[:, :1] + np.arange(width)
    valid = idx < spans[:, 1:]
    idx = np.where(valid, idx, 0)
    return np.where(valid, seqs.items[idx], 0), valid


def train_batch(seqs: Sequences, spans: np.ndarray) -> tuple[np.ndarray, ...]:
    """(inputs [B, T], targets [B, T], target weights [B, T]; 0 marks padding)."""
    width = int((spans[:, 1] - spans[:, 0]).max())
    items, valid = gather_windows(seqs, spans, width)
    idx = np.where(valid, spans[:, :1] + np.arange(width), 0)
    w = np.where(valid, seqs.weights[idx], 0.0).astype(np.float32)
    return items[:, :-1], items[:, 1:], w[:, 1:]


# ---------------------------------------------------------------- network

class ItemEncoder(nn.Module):
    """Maps item indices to vectors. Subclasses decide how (free ID table, Semantic IDs, ...)."""
    n_items: int

    def all_items(self, chunk: int = 1 << 16) -> torch.Tensor:
        """[n_items, d] matrix for full-catalog scoring, built in chunks to bound memory."""
        dev = next(self.parameters()).device
        return torch.cat([self(torch.arange(s, min(s + chunk, self.n_items), device=dev))
                          for s in range(0, self.n_items, chunk)])


class IDItemEncoder(ItemEncoder):
    """One free vector per item: the original SASRec item table."""

    def __init__(self, n_items: int, dim: int):
        super().__init__()
        self.n_items = n_items
        self.emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb(idx)

    def all_items(self, chunk: int = 1 << 16) -> torch.Tensor:
        return self.emb.weight


class SASRecNet(nn.Module):
    """Item vectors + learned positions -> causal pre-LN transformer -> hidden state per step."""

    def __init__(self, items: ItemEncoder, cfg: SASRecConfig):
        super().__init__()
        self.items = items
        self.pos = nn.Embedding(cfg.max_len, cfg.dim)
        nn.init.normal_(self.pos.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(cfg.dim, cfg.n_heads, 4 * cfg.dim, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """[B, T] item indices -> [B, T, d] states; state t has seen items 0..t only."""
        T = seq.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=seq.device)
        x = self.drop(self.items(seq) + self.pos.weight[:T])
        return self.norm(self.blocks(x, mask=mask, is_causal=True))


def sampling_log_q(seqs: Sequences, n_items: int, n_inbatch: int, n_uniform: int) -> torch.Tensor:
    """log of item j's expected count among the sampled candidates (the logQ correction).

    In-batch candidates are drawn from target positions, i.e. in proportion to item
    frequency p(j); uniform ones with probability 1/|I|. E[count_j] = K_b p(j) + K_u / |I|.
    """
    freq = np.bincount(seqs.items, minlength=n_items).astype(np.float64)
    expected = n_inbatch * freq / max(freq.sum(), 1.0) + n_uniform / n_items
    return torch.from_numpy(np.log(expected + 1e-12)).float()


def sampled_softmax_loss(h: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
                         items: ItemEncoder, log_q: torch.Tensor,
                         n_inbatch: int, n_uniform: int) -> torch.Tensor:
    """Weighted mean over target positions of -log softmax(target | shared sampled negatives)."""
    keep = weights > 0
    if not keep.any():  # e.g. "weighted:0" and a batch of only recommended targets
        return h.sum() * 0.0
    h, y, w = h[keep], targets[keep], weights[keep]
    cand = torch.cat([y[torch.randint(len(y), (n_inbatch,), device=y.device)],
                      torch.randint(items.n_items, (n_uniform,), device=y.device)])
    # Both logits in fp32 with autocast off: under bf16 autocast the matmul would round the
    # negatives but not the positive dot product, a systematic bias in the softmax.
    with torch.autocast(h.device.type, enabled=False):
        h = h.float()
        pos = (h * items(y).float()).sum(-1) - log_q[y]
        neg = h @ items(cand).float().T - log_q[cand]
    neg = neg.masked_fill(cand[None, :] == y[:, None], float("-inf"))
    logits = torch.cat([pos[:, None], neg], dim=1)
    nll = F.cross_entropy(logits, torch.zeros(len(y), dtype=torch.long, device=y.device),
                          reduction="none")
    return (nll * w).sum() / w.sum().clamp_min(1e-8)


# ---------------------------------------------------------------- recommender

def resolve_state_filter(state_filter: str, history: str | None, train_filter: str) -> str:
    """Map the old `history` cfg key onto state_filter (kept so old --cfg lines and
    checkpoints still work): "all" -> "all", "filtered" -> the training condition."""
    if history is None:
        return state_filter
    if history not in ("filtered", "all"):
        raise ValueError(f"history must be 'filtered' or 'all', got {history!r}")
    return "all" if history == "all" else train_filter


def seed_everything(seed: int) -> np.random.Generator:
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


class SASRec(Recommender):
    """SASRec trained with sampled softmax + logQ; see the module docstring for why."""
    name = "sasrec"
    supports_weights = True   # "weighted:<w>" scales each target's loss by its weight
    needs_val_split = True    # the experiment runner passes val_split for test-mode fits

    def __init__(self, **cfg):
        self._legacy_history = cfg.pop("history", None)  # old name of state_filter
        self.state_filter = "all"
        self.cfg = SASRecConfig(**cfg)
        self.net: SASRecNet | None = None
        self._hist_cache: tuple[int, Sequences] | None = None
        self.val_curve: list[dict] = []

    # -- construction hooks (SID-SASRec overrides these) -------------------------------

    def _item_encoder(self, n_items: int) -> ItemEncoder:
        return IDItemEncoder(n_items, self.cfg.dim)

    def _init_kwargs(self) -> dict:
        """Constructor arguments besides cfg that a checkpoint must store."""
        return {}

    @property
    def device(self) -> torch.device:
        name = self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(name)

    # -- training ----------------------------------------------------------------------

    def fit(self, split: Split, train_filter: str = "all", state_filter: str = "all",
            val_split: Split | None = None, data_root: str | None = None, **cfg) -> "SASRec":
        """Learn from filter_train(split, train_filter); condition on user_state(split,
        state_filter) at recommend time. data_root is accepted for runner compatibility."""
        legacy = cfg.pop("history", self._legacy_history)
        self.state_filter = resolve_state_filter(state_filter, legacy, train_filter)
        self.cfg = replace(self.cfg, **cfg)
        epochs, self.val_curve = self.cfg.epochs, []
        allow_stop = self.cfg.early_stop
        if val_split is not None and split.mode == "test" and allow_stop:
            self._train(val_split, train_filter, epochs, early_stop=True)
            self.val_curve, epochs = self.history, self.best_epoch  # stage 1 curve kept
        self._train(split, train_filter, epochs, early_stop=allow_stop and split.mode == "val")
        if self.early_stopped:
            self.val_curve = self.history
        return self

    def _train(self, split: Split, train_filter: str, epochs: int, early_stop: bool) -> None:
        """Train from scratch for up to `epochs`; with early_stop, select on the split's own
        val targets and restore the best weights. Sets self.early_stopped (ranker checks it)."""
        c, dev = self.cfg, self.device
        rng = seed_everything(c.seed)
        self.train_filter, self.early_stopped = train_filter, early_stop
        self._hist_cache = None
        seqs = build_sequences(split, train_filter, c.seed)
        spans = make_windows(seqs, c.max_len)
        self.net = SASRecNet(self._item_encoder(split.n_items), c).to(dev)
        self.popular = np.argsort(-np.bincount(seqs.items, minlength=split.n_items))[:1000]
        log_q = sampling_log_q(seqs, split.n_items, c.n_inbatch_neg, c.n_uniform_neg).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        self.history, best, best_state, bad = [], -math.inf, None, 0
        self.best_epoch = epochs
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            loss = self._train_epoch(seqs, spans, opt, log_q, rng)
            score = self.val_ndcg10(split) if early_stop else float("nan")
            self.history.append({"epoch": epoch, "loss": loss, "val_ndcg10": score})
            # one line per epoch: long GPU runs are otherwise silent for hours
            print(f"[{self.name}] {split.mode} epoch {epoch}/{epochs} loss={loss:.4f} "
                  f"val_ndcg10={score:.4f} {time.time() - t0:.0f}s", flush=True)
            if not early_stop:
                continue
            if score > best:
                best, bad, self.best_epoch = score, 0, epoch
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= c.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)

    def _train_epoch(self, seqs: Sequences, spans: np.ndarray, opt, log_q: torch.Tensor,
                     rng: np.random.Generator) -> float:
        """One pass over all windows in random order; returns the mean training loss."""
        c, dev = self.cfg, self.device
        self.net.train()
        order, losses = rng.permutation(len(spans)), []
        for s in range(0, len(order), c.batch_size):
            inp, tgt, w = (torch.from_numpy(a).to(dev, non_blocking=True)
                           for a in train_batch(seqs, spans[order[s:s + c.batch_size]]))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                h = self.net(inp)
                loss = sampled_softmax_loss(h, tgt, w, self.net.items, log_q,
                                            c.n_inbatch_neg, c.n_uniform_neg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    def val_ndcg10(self, split: Split) -> float:
        """Listen+ NDCG@10 on the split's own targets (a fixed user subsample for speed)."""
        users = split.eval_users("listen_plus").to_numpy().astype(np.int64)
        n = self.cfg.val_users
        if n and len(users) > n:
            users = np.sort(np.random.default_rng(0).choice(users, n, replace=False))
        res = evaluate(self.recommend(users, 10, split), users, split.targets,
                       split.n_items, ks=(10,))
        return res.means["ndcg@10"]

    # -- inference ---------------------------------------------------------------------

    def _histories(self, split: Split) -> Sequences:
        """User state = user_state(split, state_filter) as sequences (cached per split)."""
        if self._hist_cache is None or self._hist_cache[0] != id(split):
            state = user_state(split, self.state_filter, self.cfg.seed)
            self._hist_cache = (id(split), to_sequences(state, split.n_users))
        return self._hist_cache[1]

    @torch.no_grad()
    def user_states(self, users: np.ndarray, split: Split) -> tuple[torch.Tensor, np.ndarray]:
        """Hidden state after each user's last max_len Listen+ items, and the history lengths."""
        seqs, L = self._histories(split), self.cfg.max_len
        hi = seqs.offsets[users + 1]
        spans = np.stack([np.maximum(seqs.offsets[users], hi - L), hi], axis=1)
        items, valid = gather_windows(seqs, spans, L)
        lengths = valid.sum(1)
        h = self.net(torch.from_numpy(items).to(self.device))
        last = torch.from_numpy(np.maximum(lengths - 1, 0)).to(self.device)
        return h[torch.arange(len(users), device=self.device), last], lengths

    @torch.no_grad()
    def score(self, users: np.ndarray, split: Split, items: np.ndarray | None = None) -> np.ndarray:
        """Raw scores [len(users), n_items] (or only the given item columns), e.g. for a ranker."""
        self.net.eval()
        mat = self.net.items.all_items()
        if items is not None:
            mat = mat[torch.from_numpy(np.asarray(items)).to(self.device)]
        h, _ = self.user_states(np.asarray(users, dtype=np.int64), split)
        return (h @ mat.T).float().cpu().numpy()

    @torch.no_grad()
    def recommend(self, users: np.ndarray, k: int, split: Split) -> np.ndarray:
        """Top-k over the full catalog, users in chunks. No Listen+ history -> most popular."""
        self.net.eval()
        users = np.asarray(users, dtype=np.int64)
        mat = self.net.items.all_items().float()
        out = []
        for s in range(0, len(users), self.cfg.rec_chunk):
            h, lengths = self.user_states(users[s:s + self.cfg.rec_chunk], split)
            top = (h.float() @ mat.T).topk(k, dim=1).indices.cpu().numpy()
            top[lengths == 0] = self.popular[:k]
            out.append(top)
        return np.concatenate(out).astype(np.int64)

    def report(self) -> dict:
        """Picked up by the experiment runner. `history` is the final training run;
        `val_curve` is the run scored on val NDCG@10 each epoch (stage 1 of a two-stage
        fit, or the fit itself on a val split), empty when no epoch was selected."""
        return {"best_epoch": self.best_epoch, "early_stopped": self.early_stopped,
                "state_filter": self.state_filter, "history": self.history,
                "val_curve": self.val_curve}

    # -- checkpoints -------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save({"cls": type(self).__name__, "cfg": asdict(self.cfg),
                    "init": self._init_kwargs(), "n_items": self.net.items.n_items,
                    "state": self.net.state_dict(), "train_filter": self.train_filter,
                    "state_filter": self.state_filter, "popular": self.popular,
                    "best_epoch": self.best_epoch, "early_stopped": self.early_stopped,
                    "history": self.history, "val_curve": self.val_curve}, path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "SASRec":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(**ck["init"], **{**ck["cfg"], "device": device})
        legacy = ck["cfg"].get("history")
        model.net = SASRecNet(model._item_encoder(ck["n_items"]), model.cfg)
        model.net.load_state_dict(ck["state"])
        model.net.to(model.device)
        for key in ("train_filter", "popular", "best_epoch", "history"):
            setattr(model, key, ck[key])
        # checkpoints from before the state_filter change carry the `history` cfg key
        model.state_filter = ck.get("state_filter") or resolve_state_filter(
            "all", legacy, ck["train_filter"])
        model.val_curve, model.early_stopped = ck.get("val_curve", []), ck.get("early_stopped")
        return model
