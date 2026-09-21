#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_partial_5traj_v1
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
MANIFEST=$OUT/cache_n70000/manifest.json
RUN_ROOT=$OUT/short200_70k_seed17

mkdir -p "$OUT/logs" "$RUN_ROOT"

run_model() {
  local gpu=$1
  local label=$2
  local model=$3
  local init=$4
  local extra=()
  if [[ "$init" == geopt_pretrained ]]; then
    extra=(--pretrained-checkpoint /essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt)
  fi
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0.py" \
    --manifest "$MANIFEST" --output-dir "$RUN_ROOT/$label" \
    --model "$model" --initialization "$init" --points 70000 --epochs 200 \
    --min-epochs 200 --early-stop-patience 500 --early-stop-smoothing 5 \
    --early-stop-min-relative-improvement 0.0025 --validation-every 25 \
    --validation-rollout-steps 50 --steps-per-epoch 12 --seed 17 --subset-seed 20260803 \
    --u-ref 8 --l-ref 1 --device cuda --allow-unhashed-data "${extra[@]}" \
    > "$OUT/logs/short200_${label}_seed17.log" 2>&1
}

# These use the same two A800 cards as the ongoing strict track. They are
# deliberately a separate fixed-budget report track and do not alter it.
run_model 1 dynamic_geopt dynamic_transolver geopt_pretrained &
run_model 3 dynamic_scratch dynamic_transolver from_scratch &
run_model 1 mgn_knn mgn_knn from_scratch &
run_model 3 sdf_gns sdf_gns from_scratch &
wait
"$PY" "$ROOT/scripts/report_h1_16wind_short200.py" --run-root "$RUN_ROOT" \
  --output "$RUN_ROOT/SHORT_BUDGET_200E_REPORT_ZH.md"
