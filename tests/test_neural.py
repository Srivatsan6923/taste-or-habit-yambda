"""Neural-area tests: SASRec, RQ-VAE Semantic IDs, SID-SASRec. CPU, tiny configs.

The data is a small synthetic set from src.data.synthetic.generate with a stronger taste
signal than data/synth (10 taste clusters, 20% recommended events, few repeats). On
data/synth, popularity explains almost everything (a popularity + history blend beats
MostPop by only ~4%), which makes "beats MostPop" a coin flip for any model, hence the
separate generator here.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import torch

from src.data.load import align_embeddings, load_embeddings, load_events
from src.data.split import global_temporal_split
from src.data.synthetic import generate
from src.eval.metrics import evaluate
from src.models.pop import MostPop
from src.models.rqvae import RQVAEConfig, semantic_ids, sid_stats, train_rqvae
from src.models.sasrec import (IDItemEncoder, SASRec, SASRecConfig, SASRecNet, Sequences,
                               build_sequences, make_windows, sampled_softmax_loss,
                               sampling_log_q, train_batch)
from src.models.sid_sasrec import SIDOnlySASRec, SIDSASRec, sid_tokens

torch.set_num_threads(1)

FAST = dict(max_len=50, dim=32, n_layers=1, n_heads=1, batch_size=16, n_inbatch_neg=256,
            n_uniform_neg=256, dropout=0.1, lr=3e-3, device="cpu")
RQ_FAST = dict(epochs=40, batch_size=128, kmeans_iters=15, device="cpu")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth_neural")
    events, emb = generate(n_users=500, n_items=2000, n_clusters=10, mean_events_per_user=250,
                           rec_share=0.2, repeat_prob=0.1, seed=1)
    events.to_parquet(out / "multi_event.parquet", index=False)
    emb.to_parquet(out / "embeddings.parquet", index=False)
    return out


@pytest.fixture(scope="module")
def splits(root):
    ev = load_events(root, expected_span_days=(20, 80))
    ids, _, _ = load_embeddings(root)
    return {m: global_temporal_split(ev, embedding_item_ids=ids, mode=m) for m in ("val", "test")}


@pytest.fixture(scope="module")
def sasrec(splits):
    return SASRec(**FAST, epochs=4, patience=4).fit(splits["val"])


@pytest.fixture(scope="module")
def sids(root, splits):
    ids, matrix, _ = load_embeddings(root)
    emb, has = align_embeddings(splits["val"].item_index, ids, matrix)
    model = train_rqvae(emb[has], RQVAEConfig(**RQ_FAST))
    s = semantic_ids(model, emb, has)
    return s, has, sid_stats(model, emb, has, s)


def ndcg10(model, split) -> float:
    users = split.eval_users().to_numpy().astype(np.int64)
    return evaluate(model.recommend(users, 10, split), users, split.targets, split.n_items,
                    ks=(10,)).means["ndcg@10"]


# ---------------------------------------------------------------- SASRec internals

def test_windows_make_every_event_a_target_once():
    seqs = Sequences(items=np.arange(23), weights=np.ones(23, np.float32),
                     offsets=np.array([0, 1, 11, 23]))  # user 0 has a single event
    spans = make_windows(seqs, max_len=4)
    _, tgt, w = train_batch(seqs, spans)
    targets = np.sort(tgt[w > 0])
    expected = np.r_[np.arange(2, 11), np.arange(12, 23)]  # all but each user's first event
    np.testing.assert_array_equal(targets, expected)
    assert (spans[:, 1] - spans[:, 0]).max() <= 5


def test_forward_shapes_and_finite_loss():
    cfg = SASRecConfig(**{**FAST, "max_len": 12})
    net = SASRecNet(IDItemEncoder(100, cfg.dim), cfg)
    seqs = Sequences(np.random.default_rng(0).integers(0, 100, 60), np.ones(60, np.float32),
                     np.array([0, 30, 60]))
    inp, tgt, w = (torch.from_numpy(a) for a in train_batch(seqs, make_windows(seqs, 12)))
    h = net(inp)
    assert h.shape == (*inp.shape, cfg.dim)
    log_q = sampling_log_q(seqs, 100, 32, 32)
    loss = sampled_softmax_loss(h, tgt, w, net.items, log_q, 32, 32)
    assert torch.isfinite(loss) and loss.item() > 0


def test_causal_mask_hides_the_future():
    cfg = SASRecConfig(**{**FAST, "max_len": 8, "dropout": 0.0})
    net = SASRecNet(IDItemEncoder(50, cfg.dim), cfg).eval()
    a = torch.tensor([[1, 2, 3, 4, 5, 6]])
    b = torch.tensor([[1, 2, 3, 9, 9, 9]])
    with torch.no_grad():
        torch.testing.assert_close(net(a)[:, :3], net(b)[:, :3])


# ---------------------------------------------------------------- SASRec end to end

def test_sasrec_learns_and_beats_mostpop(sasrec, splits):
    losses = [h["loss"] for h in sasrec.history]
    assert all(np.isfinite(losses)) and losses[-1] < losses[0]
    pop = ndcg10(MostPop().fit(splits["val"]), splits["val"])
    best = max(h["val_ndcg10"] for h in sasrec.history)
    assert best > 1.15 * pop, (best, pop)


def test_recommend_shape_and_scores(sasrec, splits):
    split = splits["val"]
    users = split.eval_users().to_numpy()[:7]
    recs = sasrec.recommend(users, 25, split)
    assert recs.shape == (7, 25) and recs.dtype == np.int64
    assert all(len(set(r)) == 25 for r in recs)
    scores = sasrec.score(users, split)
    assert scores.shape == (7, split.n_items) and np.isfinite(scores).all()


def test_checkpoint_roundtrip(sasrec, splits, tmp_path):
    users = splits["val"].eval_users().to_numpy()[:20]
    sasrec.save(tmp_path / "sasrec.pt")
    loaded = SASRec.load(tmp_path / "sasrec.pt", device="cpu")
    np.testing.assert_array_equal(loaded.recommend(users, 10, splits["val"]),
                                  sasrec.recommend(users, 10, splits["val"]))


def test_test_fit_uses_epoch_count_from_val(splits):
    m = SASRec(**FAST, epochs=2, patience=1).fit(splits["test"], val_split=splits["val"])
    assert len(m.history) == m.best_epoch <= 2
    assert all(np.isnan(h["val_ndcg10"]) for h in m.history)  # no peeking at test targets
    curve = m.report()["val_curve"]                               # stage 1 is kept
    assert len(curve) >= m.best_epoch and all(np.isfinite(h["val_ndcg10"]) for h in curve)
    assert {"epoch", "loss", "val_ndcg10"} <= set(curve[0])


def test_early_stop_off_trains_fixed_epochs_on_val(splits):
    m = SASRec(**FAST, epochs=2, patience=1, early_stop=False).fit(splits["val"])
    assert m.early_stopped is False and len(m.history) == m.best_epoch == 2
    assert all(np.isnan(h["val_ndcg10"]) for h in m.history) and m.report()["val_curve"] == []


def test_weighted_filter_scales_targets(splits):
    m = SASRec(**FAST, epochs=1).fit(splits["val"], "weighted:0.25")
    assert np.isfinite(m.history[0]["loss"])
    w = np.unique(build_sequences(splits["val"], "weighted:0.25").weights)
    np.testing.assert_allclose(w, [0.25, 1.0])


def test_state_filter_sets_recommend_time_history(splits):
    """Same organic-trained weights; only the user state differs."""
    split = splits["val"]
    cfg = {**FAST, "epochs": 1, "early_stop": False}
    full = SASRec(**cfg).fit(split, "organic")                       # default state: all
    org = SASRec(**cfg).fit(split, "organic", state_filter="organic")
    for a, b in zip(full.net.state_dict().values(), org.net.state_dict().values()):
        torch.testing.assert_close(a, b)
    assert full.state_filter == "all" and org.state_filter == "organic"
    assert len(full._histories(split).items) == split.train_listens_plus.height
    users = split.eval_users().to_numpy()[:100]
    assert (full.recommend(users, 10, split) != org.recommend(users, 10, split)).any()
    legacy = SASRec(**cfg, history="filtered").fit(split, "organic")  # old cfg name
    assert legacy.state_filter == "organic"


# ---------------------------------------------------------------- RQ-VAE

def test_rqvae_semantic_ids(sids):
    s, has, stats = sids
    assert s.shape == (len(has), 4) and s.dtype == np.int32
    assert (s[~has, :3] == 256).all() and (s[has, :3] < 256).all()
    assert len(np.unique(s, axis=0)) == len(s)          # dedup column makes IDs unique
    assert stats["collision_rate"] < 0.5
    assert np.isfinite(stats["recon_mse"])
    assert all(lv["perplexity"] > 5 for lv in stats["levels"])  # 10 planted clusters


def test_sid_tokens_share_prefixes():
    s = np.array([[1, 2, 3, 0], [1, 2, 4, 0], [1, 5, 3, 0]])
    tok, vocab = sid_tokens(s, "prefix")
    assert tok[0, 0] == tok[1, 0] == tok[2, 0]   # same level-1 code
    assert tok[0, 1] == tok[1, 1] != tok[2, 1]   # (1,2) vs (1,5)
    assert tok[0, 2] != tok[2, 2]                # (1,2,3) vs (1,5,3): prefix, not unigram
    assert vocab == 1 + 2 + 3
    uni, _ = sid_tokens(s, "unigram")
    assert uni[0, 2] == uni[2, 2]


# ---------------------------------------------------------------- SID-SASRec

def make_items_cold(split, frac: float = 0.3, seed: int = 0):
    """Drop every train event of a random share of the val-target items (with embeddings)."""
    t = split.targets.filter(pl.col("target_type") == "listen_plus")
    items = np.unique(t["i"].to_numpy())
    cold = np.random.default_rng(seed).choice(items, int(frac * len(items)), replace=False)
    keep = ~pl.col("i").is_in(cold.tolist())
    return replace(split, train=split.train.filter(keep),
                   train_listens_plus=split.train_listens_plus.filter(keep)), cold


def cold_item_auc(model, split, cold: np.ndarray) -> float:
    """Mean over users of P(score of a cold target > score of a cold non-target)."""
    t = split.targets.filter((pl.col("target_type") == "listen_plus")
                             & pl.col("i").is_in(cold.tolist()))
    users = np.unique(t["u"].to_numpy())
    scores = model.score(users, split, items=cold)
    col = {int(i): j for j, i in enumerate(cold)}
    aucs = []
    for r, u in enumerate(users):
        pos = np.zeros(len(cold), bool)
        pos[[col[int(i)] for i in t.filter(pl.col("u") == u)["i"]]] = True
        if pos.all():
            continue
        ranks = scores[r].argsort().argsort() + 1
        n_pos = pos.sum()
        aucs.append((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (~pos).sum()))
    return float(np.mean(aucs))


def test_sid_sasrec_scores_cold_items(sids, splits, tmp_path):
    s, has, _ = sids
    cold_split, cold = make_items_cold(splits["val"])
    cold = cold[has[cold]]  # an item without audio has nothing to generalize from
    assert not cold_split.train_listens_plus["i"].is_in(cold.tolist()).any()
    cfg = {**FAST, "epochs": 4, "patience": 4}
    sid = SIDSASRec(sids=s, mode="sid_only", **cfg).fit(cold_split)
    ids = SASRec(**cfg).fit(cold_split)
    sid_auc, id_auc = cold_item_auc(sid, cold_split, cold), cold_item_auc(ids, cold_split, cold)
    assert sid_auc > 0.6 and sid_auc > id_auc + 0.05, (sid_auc, id_auc)

    users = cold_split.eval_users().to_numpy()[:10]
    sid.save(tmp_path / "sid.pt")
    loaded = SIDSASRec.load(tmp_path / "sid.pt", device="cpu")
    np.testing.assert_array_equal(loaded.recommend(users, 10, cold_split),
                                  sid.recommend(users, 10, cold_split))


def test_sid_only_gives_no_content_items_distinct_vectors(sids):
    s, has, _ = sids
    assert (~has).sum() >= 2
    m = SIDSASRec(sids=s, has_emb=has, mode="sid_only", **FAST)
    enc = m._item_encoder(len(s))
    assert enc.free.num_embeddings == (~has).sum()       # free vectors for no-audio items only
    with torch.no_grad():
        vec = enc(torch.arange(len(s))).numpy()
    no_audio = vec[~has]
    assert len(np.unique(no_audio.round(6), axis=0)) == len(no_audio)
    plain = vec[has] - enc.sid(enc.tokens[torch.from_numpy(np.flatnonzero(has))]).sum(-2).detach().numpy()
    np.testing.assert_allclose(plain, 0, atol=1e-6)      # audio items: SID tokens alone


def test_sid_plus_id_trains_from_data_root(root, splits, tmp_path):
    path = str(tmp_path / "sids.npy")
    m = SIDSASRec(mode="sid_plus_id", **FAST, epochs=1).fit(
        splits["val"], data_root=str(root), rqvae=RQ_FAST, sid_path=path)
    stats = m.report()["sid_stats"]
    assert (tmp_path / "sids.npy").exists() and stats["collision_rate"] < 0.5
    assert 0 < stats["coverage_catalog"] < 1 and 0 < stats["coverage_target_items"] <= 1
    assert np.isfinite(m.history[0]["loss"])
    assert m.recommend(splits["val"].eval_users().to_numpy()[:5], 10, splits["val"]).shape == (5, 10)
    # a second fit reuses the cached SIDs and still reports the tokenizer stats
    again = SIDOnlySASRec(**FAST, epochs=1).fit(splits["val"], sid_path=path)
    cached = again.report()["sid_stats"]
    assert cached["recon_mse"] == stats["recon_mse"]
    assert cached["coverage_target_items"] == stats["coverage_target_items"]
    np.testing.assert_array_equal(again.has_emb, m.has_emb)
