#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_partial_5traj_v1
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
MANIFEST=$OUT/cache_n70000/manifest.json
RUN_ROOT=$OUT/short500_70k_seed17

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
    --model "$model" --initialization "$init" --points 70000 --epochs 500 \
    --min-epochs 250 --early-stop-patience 150 --early-stop-smoothing 5 \
    --early-stop-min-relative-improvement 0.001 --validation-every 10 \
    --validation-rollout-steps 50 --steps-per-epoch 12 --seed 17 --subset-seed 20260803 \
    --u-ref 8 --l-ref 1 --device cuda --allow-unhashed-data "${extra[@]}" \
    > "$OUT/logs/short500_${label}_seed17.log" 2>&1
}

# The user explicitly authorized using otherwise-idle CUDA capacity on the
# CFD cards. Each run is independent of the long 3000-epoch track.
run_model 0 dynamic_geopt dynamic_transolver geopt_pretrained &
run_model 2 dynamic_scratch dynamic_transolver from_scratch &
run_model 4 mgn_knn mgn_knn from_scratch &
run_model 6 sdf_gns sdf_gns from_scratch &
wait
"$PY" "$ROOT/scripts/report_h1_16wind_short200.py" --run-root "$RUN_ROOT" \
  --output "$RUN_ROOT/SHORT_BUDGET_500E_REPORT_ZH.md"
