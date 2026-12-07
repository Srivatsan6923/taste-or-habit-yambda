# Taste or habit? Organic vs. recommendation-driven listening in Yambda-50M

[![tests](https://github.com/Srivatsan6923/taste-or-habit-yambda/actions/workflows/tests.yml/badge.svg)](https://github.com/Srivatsan6923/taste-or-habit-yambda/actions/workflows/tests.yml)

Yambda-50M (Yandex Music, 2025) has 47.8M events from 10,000 users over 934,057 tracks, and every
event carries an `is_organic` flag: either the user started the track (search, library) or the app's
recommender did. The [Yambda paper](https://arxiv.org/abs/2505.22238) benchmarks recommenders on this
data but leaves the flag as future work.

This project reproduces the paper's Listen+ benchmark, adds five models of its own, then uses the flag to ask what
models trained on these logs actually learn: the listener's taste, their habits, or the old
recommender's choices.

The full write-up, with code excerpts, every table and the related work, is the notebook
[`taste_or_habit.ipynb`](taste_or_habit.ipynb).

## Results

Unless noted, numbers are NDCG@10 on the held-out last day, ranking the full 934K-track catalog for
the 4,600 users who have a Listen+ (played at least half the track) that day. Intervals are 95%
bootstrap CIs over users, and every claimed difference is a paired bootstrap test with Holm correction.

- Most of the accuracy is habit. UserHistory, which only replays a user's own recent tracks, scores
  0.220. The best learned retriever, ItemKNN, scores 0.121. In the logs, 83% of organic Listen+
  plays and 63% of recommended ones are tracks the user had already played.
- Models partly learn the old recommender. Compared with a random sample of the same size, training
  on organic listens only lowers NDCG@10 on recommended targets by 14 to 46% for every learned model
  (ItemKNN: 0.023 to 0.012). iALS trained on recommended listens only gets better at predicting
  recommended plays than organic ones (imitation index 1.12, against 0.80 when trained on
  everything). And the model leaderboard on organic targets barely agrees with the one on recommended
  targets (Kendall tau between -0.05 and 0.33).
- A second-stage ranker that knows the source beats habit. LightGBM LambdaRank over candidates from
  ItemKNN, SASRec, UserHistory and DecayPop reaches 0.2325, which is +0.013 [0.010, 0.016] over
  UserHistory. In the feature-group ablation, the largest step comes from the user's and the track's
  organic share. The cost is novel tracks, where it does worse than DecayPop.
- Semantic IDs from audio did not help. SID-SASRec (RQ-VAE codes over the audio embeddings, plus an
  ID vector) is 0.003 above SASRec and not significant on any slice. Without the ID vector it is
  significantly worse on novel and long-tail tracks.

Reproduction against the paper's 50M Listen+ table:

| Model | NDCG@10 | paper | Recall@100 | paper |
|---|---:|---:|---:|---:|
| MostPop | 0.0174 | 0.0186 | 0.0353 | 0.0321 |
| DecayPop | 0.0254 | 0.0260 | 0.0558 | 0.0479 |
| iALS | 0.0425 | 0.0407 | 0.1027 | 0.0808 |
| BPR | 0.0233 | 0.0389 | 0.0531 | 0.0836 |
| ItemKNN | 0.1214 | 0.0781 | 0.2232 | 0.1297 |
| SASRec | 0.1055 | 0.0748 | 0.1923 | 0.1026 |
| AudioKNN | 0.0738 | | 0.1183 | |
| SID-SASRec | 0.1086 | | 0.2010 | |
| UserHistory | 0.2196 | | 0.3112 | |
| LambdaRank ranker | 0.2325 | | 0.3453 | |

The popularity models and iALS land within 0.002 of the paper. ItemKNN is higher because it was tuned
on the validation day. SASRec is higher because I replaced the paper's loss (binary cross-entropy with
one random negative) with a sampled softmax over about 8,000 negatives with logQ correction. BPR is
lower, most likely for the reason SASRec improved: one negative per pair, plus the smallest tuning
budget.

![NDCG@10 by target slice](figures/ndcg_by_slice.png)

## Setup

- Split: one global cutoff for all users, as in the paper. The last day is the test set, with a
  30-minute gap before it; the day before is the validation set, and all tuning happens there.
  Asserts check for leakage every time a split is built.
- Metrics: NDCG, Recall and Coverage at 10 and 100 over the full catalog, with no sampled negatives.
  Scores are kept per user, so every comparison is paired over the same users.
- Training conditions: `all`, `organic`, `recommended`, `random_matched` (a random sample of all
  events, the same size as `organic`) and `weighted:0.5`. The condition only changes the data a model
  learns its parameters from. At recommendation time every model sees the user's full history, so
  the comparison isolates what was learned.
- Scale: ItemKNN computes cosine similarity in memory-bounded blocks and keeps the top neighbours per
  track (7 minutes on a CPU for 934K tracks). SASRec uses 4,096 in-batch plus 4,096 uniform
  negatives with logQ correction, with the logits in fp32. Full-catalog scoring runs over chunks of
  users.
- Ranker: trained on validation-day labels with retrievers fit up to the validation cutoff, then the
  retrievers are refit up to the test cutoff, so it never sees a test label.

## Layout

```
taste_or_habit.ipynb   write-up with rendered outputs: task, EDA, models, results, related work
src/data/              loader (infers the undocumented timestamp unit), temporal split, synthetic data
src/eda/               the EDA analyses and figures
src/eval/              full-catalog metrics, target slices, bootstrap CIs, paired tests, sanity checks
src/models/            popularity, UserHistory, ItemKNN, iALS, BPR, SASRec, RQ-VAE, SID-SASRec,
                       AudioKNN, LambdaRank ranker, Optuna tuning
src/experiments/       runner (model x training condition x seed), result files, report tables
tests/                 127 tests on synthetic data, CPU only
scripts/               embedding preparation and the full pipeline
results/               per-run JSON, per-user metric arrays, tuning trials, tables.md
figures/               EDA figures
```

## Running it

Tested with Python 3.11, torch 2.6, polars 1.43, implicit 0.7.3 and lightgbm 4.7.

```bash
pip install -r requirements.txt
python -m src.data.synthetic --out data/synth
python -m pytest tests -q      # 127 tests, about 3 minutes on a laptop CPU
```

Every table can be rebuilt from the per-user results in `results/`, without the dataset:

```bash
python -m src.experiments.report --results results --boot 5000 --out results/tables.md
```

To rerun everything on the real data:

1. From the Hugging Face repo [`yandex/yambda`](https://huggingface.co/datasets/yandex/yambda),
   download `flat/50m/multi_event.parquet` into `data/raw/50m/`, and the embeddings file. The
   embeddings cover all 7.7M Yambda tracks, so cut them down to this catalog:
   `python scripts/prepare_embeddings.py <path>/embeddings.parquet data/raw/50m`
2. `bash scripts/run_all.sh data/raw/50m "200 400" results` tunes the classical models, then runs
   every model under every training condition, the ranker and its ablation, extra seeds, and the
   tables. It can be resumed after a crash by running the same command. The neural models need a GPU:
   on a 24 GB RTX A5000, one SASRec run took about 40 minutes and SID-SASRec about 73.
3. Re-run the notebook from the repo root with
   `jupyter nbconvert --to notebook --execute taste_or_habit.ipynb --inplace`.

## Limitations

- The test set is a single day, so the intervals cover variation across users, not across days.
- Organic listening isn't random exposure, so the organic vs. recommended results are observational.
- Yambda doesn't record how likely each track was to be shown, so there is no propensity correction.

## Background

Built as the final project for CSE 258R at UC San Diego (fall 2026). The data is Yambda by Yandex,
released under the Apache 2.0 license; the paper is Ploshkin et al., "Yambda-5B: A Large-Scale
Multi-modal Dataset for Ranking And Retrieval", arXiv:2505.22238.
