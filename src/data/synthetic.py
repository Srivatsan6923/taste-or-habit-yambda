"""Synthetic data with the exact Yambda flat-file schema.

Why: the real Yambda files cannot be downloaded in the build environment, so every module is
developed and tested against this generator, then run unchanged on the real data.

The generator plants the two effects the project studies, so the pipeline can be checked
end to end:
  * an "incumbent recommender" that drives roughly half of all listens and is biased toward
    popular tracks (recommendation-driven events, is_organic = False);
  * organic listens that follow each user's own taste over latent clusters, with heavy
    re-listening, as in real music consumption.
Item audio embeddings are cluster centroids plus noise, so content-based models have signal.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

EVENT_TYPES = ("listen", "like", "dislike", "unlike", "undislike")


def generate(
    n_users: int = 1500,
    n_items: int = 20000,
    n_clusters: int = 50,
    emb_dim: int = 64,
    days: int = 40,
    mean_events_per_user: int = 400,
    rec_share: float = 0.5,
    repeat_prob: float = 0.45,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (multi_event, embeddings) frames in Yambda's schema."""
    rng = np.random.default_rng(seed)

    item_cluster = rng.integers(0, n_clusters, n_items)
    centroids = rng.normal(size=(n_clusters, emb_dim))
    item_emb = centroids[item_cluster] + 0.6 * rng.normal(size=(n_items, emb_dim))
    item_pop = rng.pareto(1.2, n_items) + 1e-3          # long-tailed popularity
    pop_p = item_pop / item_pop.sum()
    track_len = rng.integers(90, 420, n_items) // 5 * 5

    user_taste = rng.dirichlet(np.full(n_clusters, 0.15), n_users)
    items_by_cluster = [np.flatnonzero(item_cluster == c) for c in range(n_clusters)]
    start = 1_700_000_000
    span = days * 86400

    rows = []
    for u in range(n_users):
        n = max(5, int(rng.poisson(mean_events_per_user)))
        ts = np.sort(start + rng.integers(0, span, n))
        history: list[int] = []
        for t in ts:
            organic = rng.random() > rec_share
            if organic and history and rng.random() < repeat_prob:
                item = history[rng.integers(len(history))]
            elif organic:
                c = rng.choice(n_clusters, p=user_taste[u])
                pool = items_by_cluster[c]
                w = pop_p[pool] ** 0.3
                item = int(rng.choice(pool, p=w / w.sum()))
            else:  # incumbent recommender: popularity with a mild taste tilt
                if rng.random() < 0.7:
                    item = int(rng.choice(n_items, p=pop_p))
                else:
                    c = rng.choice(n_clusters, p=user_taste[u])
                    item = int(rng.choice(items_by_cluster[c]))
            history.append(item)
            liked_cluster = user_taste[u, item_cluster[item]]
            played = float(np.clip(rng.beta(2 + 8 * liked_cluster, 2), 0, 1) * 100)
            rows.append((u, item, int(t), organic, "listen", round(played), track_len[item]))
            if played > 80 and rng.random() < 0.08:
                rows.append((u, item, int(t) + 5, organic, "like", None, None))
            elif played < 15 and rng.random() < 0.05:
                rows.append((u, item, int(t) + 5, organic, "dislike", None, None))

    events = pd.DataFrame(rows, columns=["uid", "item_id", "timestamp", "is_organic",
                                         "event_type", "played_ratio_pct",
                                         "track_length_seconds"])
    events["uid"] += 100_000            # raw ids are not contiguous in the real data
    events["item_id"] += 5_000_000
    events["is_organic"] = events["is_organic"].astype("int8")
    events["played_ratio_pct"] = events["played_ratio_pct"].astype("float32")
    events["track_length_seconds"] = events["track_length_seconds"].astype("float32")

    has_emb = rng.random(n_items) < 0.9  # not every track has an embedding
    emb = item_emb[has_emb].astype("float32")
    norm = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    embeddings = pd.DataFrame({
        "item_id": np.flatnonzero(has_emb) + 5_000_000,
        "embed": list(emb),
        "normalized_embed": list(norm),
    })
    return events.sort_values(["uid", "timestamp"]).reset_index(drop=True), embeddings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--items", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    events, emb = generate(n_users=a.users, n_items=a.items, seed=a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out / "multi_event.parquet", index=False)
    emb.to_parquet(out / "embeddings.parquet", index=False)
    print(f"wrote {len(events):,} events, {len(emb):,} embeddings to {out}")


if __name__ == "__main__":
    main()
