#!/usr/bin/env bash
# Retry OOM-failed formal Stage A graph tasks on a genuinely free GPU.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_full_training_multistage_v1
STAGE0=$OUT/stage0
ADMISSION=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/FULLPOINT_DATA_ADMISSION_REPORT.json
MANIFEST=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json
NORMALIZER=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json
SCALES=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1/train_wind_loss_scales.json
WINDOW=$STAGE0/stage_a_window_manifest.json
PROBE=$STAGE0/stage_a_train_probe_manifest.json
PRETRAINED=/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt
TASKS=${RETRY_TASKS:-$OUT/formal_retry.tsv}
LOCK=$OUT/formal_retry.lock
GPU_LOCK_ROOT=/tmp/h1_stage_a_gpu_locks
FREE_MEMORY_THRESHOLD_MIB=6000

mkdir -p "$OUT/logs" "$OUT/runs" "$GPU_LOCK_ROOT"
test -f "$SCALES" && test -f "$WINDOW" && test -f "$PROBE"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  printf 'mgn_knn\t43\n' >> "$TASKS"
  printf 'sdf_gns\t43\n' >> "$TASKS"
fi

echo "$(date -u +%FT%TZ) formal_retry_start threshold=${FREE_MEMORY_THRESHOLD_MIB}MiB" >> "$OUT/status.log"

claim_task() {
  flock "$LOCK" bash -c '
    tasks=$1
    line=$(head -n 1 "$tasks" || true)
    if [[ -n "$line" ]]; then
      tail -n +2 "$tasks" > "${tasks}.next"
      mv "${tasks}.next" "$tasks"
      printf "%s\n" "$line"
    fi
  ' _ "$TASKS"
}

wait_free_gpu() {
  while true; do
    while IFS= read -r line; do
      gpu=${line%%,*}
      used=${line##*,}
      used=${used//[!0-9]/}
      if [[ -n "$used" && "$used" -lt "$FREE_MEMORY_THRESHOLD_MIB" ]] && mkdir "$GPU_LOCK_ROOT/gpu_$gpu" 2>/dev/null; then
        printf '%s\n' "$gpu"
        return 0
      fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader)
    sleep 120
  done
}

run_task() {
  local label=$1 seed=$2 gpu model run
  case "$label" in
    mgn_knn|sdf_gns) model=$label ;;
    *) return 2 ;;
  esac
  run=$OUT/runs/$label/seed_$seed
  test -s "$run/summary.json" && return 0
  gpu=$(wait_free_gpu) || return 3
  echo "$(date -u +%FT%TZ) gpu=$gpu start retry_formal $label seed=$seed" >> "$OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0_stage_a.py" \
    --manifest "$MANIFEST" --admission-audit "$ADMISSION" --normalizer-path "$NORMALIZER" \
    --wind-loss-scales "$SCALES" --window-manifest "$WINDOW" --probe-manifest "$PROBE" \
    --output-dir "$run" --model "$model" --initialization from_scratch \
    --points 250000 --subset-seed 20260803 --seed "$seed" \
    --total-updates 3000 \
    --u-ref 8 --l-ref 1.82325 --lr 1e-4 --weight-decay 1e-5 --max-grad-norm 1.0 \
    --device cuda > "$OUT/logs/retry_formal_${label}_seed${seed}.log" 2>&1
  local status=$?
  rmdir "$GPU_LOCK_ROOT/gpu_$gpu" 2>/dev/null || true
  if [[ $status -ne 0 ]]; then
    echo "$(date -u +%FT%TZ) gpu=$gpu failed retry_formal $label seed=$seed" >> "$OUT/status.log"
    printf '%s\t%s\n' "$label" "$seed" >> "$OUT/failed_tasks.tsv"
    return 1
  fi
  echo "$(date -u +%FT%TZ) gpu=$gpu completed retry_formal $label seed=$seed" >> "$OUT/status.log"
}

worker() {
  local task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r label seed <<< "$task"
    run_task "$label" "$seed" || true
  done
}

for slot in 1 2; do
  worker >> "$OUT/logs/formal_retry_worker_$slot.log" 2>&1 &
done
wait
touch "$OUT/FORMAL_RETRY_FINISHED"
echo "$(date -u +%FT%TZ) formal_retry_finished" >> "$OUT/status.log"
