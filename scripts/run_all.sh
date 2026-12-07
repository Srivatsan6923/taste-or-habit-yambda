#!/usr/bin/env bash
# Full pipeline in the documented order. Real data (GPU box):
#   bash scripts/run_all.sh data/raw/50m "200 400" results
# Synthetic pipeline check (CPU):
#   CPU=1 bash scripts/run_all.sh data/synth "20 80" results_synth
set -euo pipefail
DATA=${1:-data/raw/50m}; SPAN=${2:-"200 400"}; OUT=${3:-results}
TRIALS=${TRIALS:-20}; MAXU=${MAXU:-3000}
RUN="python -m src.experiments.run --data $DATA --span-days $SPAN --out $OUT --threads 0"
FILTERS="all,organic,random_matched,recommended,weighted:0.5"

NEURAL_CFG=()
if [[ "${CPU:-0}" == "1" ]]; then  # tiny neural config so the check finishes on 2 CPU cores
  for m in sasrec sid_sasrec sid_only_sasrec; do
    NEURAL_CFG+=("$m.dim=32" "$m.n_heads=1" "$m.max_len=100" "$m.batch_size=64"
                 "$m.n_inbatch_neg=1024" "$m.n_uniform_neg=1024" "$m.epochs=8" "$m.patience=2"
                 "$m.lr=0.003" "$m.val_users=500")
  done
  TRIALS=${TRIALS_CPU:-6}; MAXU=800
fi

mkdir -p "$OUT"
# 1. tune the classical models on the validation day
python -m src.models.tune --data "$DATA" --span-days $SPAN \
  --models decaypop,history,itemknn,ials,bpr,audioknn --trials "$TRIALS" --max-users "$MAXU" \
  --out "$OUT/tuned_cfg.json" ${ITEMKNN_CAP:+--itemknn-max-user-items $ITEMKNN_CAP}
CFG="--cfg-file $OUT/tuned_cfg.json"
# 2. classical models, every training condition
$RUN $CFG --models random,mostpop,decaypop,history,itemknn,ials,bpr,audioknn --filters "$FILTERS"
# 3. neural models
$RUN $CFG --models sasrec,sid_sasrec,sid_only_sasrec --filters "$FILTERS" --cfg "${NEURAL_CFG[@]}"
# 4. second stage
$RUN $CFG --models ranker --filters all,organic --cfg "${NEURAL_CFG[@]}"
# 4b. ranker feature-group ablation (the untagged run above is the full feature set)
$RUN $CFG --models ranker --filters all --tag fg-retrieval --cfg "${NEURAL_CFG[@]}" 'ranker.feature_groups=["retrieval"]'
$RUN $CFG --models ranker --filters all --tag fg-retrieval-habit --cfg "${NEURAL_CFG[@]}" 'ranker.feature_groups=["retrieval","habit"]'
$RUN $CFG --models ranker --filters all --tag fg-retrieval-habit-popularity --cfg "${NEURAL_CFG[@]}" 'ranker.feature_groups=["retrieval","habit","popularity"]'
# 5. seed variance
$RUN $CFG --models ials,bpr,sasrec --filters all --seeds 1,2 --cfg "${NEURAL_CFG[@]}"
# 6. tables
python -m src.experiments.report --results "$OUT" --out "$OUT/tables.md"
echo "done: $OUT"
