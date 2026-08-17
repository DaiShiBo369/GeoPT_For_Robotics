#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_partial_5traj_v1
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
MANIFEST=$OUT/cache_n70000/manifest.json
STATUS=$OUT/graph_queue_status.txt
RUN_ROOT=$OUT/phase1_70k_3000e_seed17

mkdir -p "$OUT/logs" "$RUN_ROOT"

gpu_is_free() {
  local gpu=$1
  ! nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader \
    | awk -F, -v target="$gpu" '$1 ~ "GPU-" && $1 == target {found=1} END {exit found ? 1 : 0}'
}

gpu_uuid() {
  nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F, -v target="$1" '$1 == target {gsub(/ /, "", $2); print $2}'
}

launch() {
  local gpu=$1
  local label=$2
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0.py" \
    --manifest "$MANIFEST" --output-dir "$RUN_ROOT/$label" \
    --model "$label" --initialization from_scratch --points 70000 --epochs 3000 \
    --min-epochs 1500 --early-stop-patience 500 --early-stop-smoothing 5 \
    --early-stop-min-relative-improvement 0.0025 --validation-every 25 \
    --validation-rollout-steps 100 --steps-per-epoch 12 --seed 17 --subset-seed 20260803 \
    --u-ref 8 --l-ref 1 --device cuda --allow-unhashed-data \
    > "$OUT/logs/${label}_seed17.log" 2>&1
}

for label in mgn_knn sdf_gns; do
  test -f "$RUN_ROOT/$label/summary.json" && continue
  while true; do
    for gpu in 0 2 4 5 6 7; do
      uuid=$(gpu_uuid "$gpu" || true)
      if [[ -n "$uuid" ]] && gpu_is_free "$uuid"; then
        printf 'launching_%s_gpu%s %s\n' "$label" "$gpu" "$(date -u +%FT%TZ)" > "$STATUS"
        launch "$gpu" "$label"
        break 2
      fi
    done
    printf 'waiting_for_cfd_gpu_%s %s\n' "$label" "$(date -u +%FT%TZ)" > "$STATUS"
    sleep 60
  done
done
printf 'graph_queue_complete %s\n' "$(date -u +%FT%TZ)" > "$STATUS"
