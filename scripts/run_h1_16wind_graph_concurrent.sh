#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_partial_5traj_v1
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
MANIFEST=$OUT/cache_n70000/manifest.json
RUN_ROOT=$OUT/phase1_70k_3000e_seed17

run_graph() {
  local gpu=$1
  local label=$2
  test -f "$RUN_ROOT/$label/run_manifest.json" && return 0
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0.py" \
    --manifest "$MANIFEST" --output-dir "$RUN_ROOT/$label" \
    --model "$label" --initialization from_scratch --points 70000 --epochs 3000 \
    --min-epochs 1500 --early-stop-patience 500 --early-stop-smoothing 5 \
    --early-stop-min-relative-improvement 0.0025 --validation-every 25 \
    --validation-rollout-steps 100 --steps-per-epoch 12 --seed 17 --subset-seed 20260803 \
    --u-ref 8 --l-ref 1 --device cuda --allow-unhashed-data \
    > "$OUT/logs/${label}_seed17.log" 2>&1
}

run_graph 1 mgn_knn &
run_graph 3 sdf_gns &
wait
