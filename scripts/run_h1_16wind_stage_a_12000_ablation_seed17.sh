#!/usr/bin/env bash
# Queue the 12000-update raw/balanced GeoPT/scratch ablation, single seed 17.
#
# Fix vs run_h1_16wind_stage_a_12000_ablation.sh:
#   - dynamic_geopt / dynamic_scratch are initialization labels, not model names.
#     Map them to --model dynamic_transolver with the matching
#     --initialization (geopt_pretrained / from_scratch).
#   - Only seed 17 is queued (4 tasks: loss-mode x initialization).
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_stage_a_12000_ablation_seed17_v1
STAGE0=$OUT/stage0
ADMISSION=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/FULLPOINT_DATA_ADMISSION_REPORT.json
MANIFEST=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json
NORMALIZER=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json
SCALES=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1/train_wind_loss_scales.json
WINDOW=$STAGE0/stage_a_window_manifest.json
PROBE=$STAGE0/stage_a_train_probe_manifest.json
PRETRAINED=/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt
TASKS=$OUT/tasks.tsv
QUEUE_LOCK=$OUT/queue.lock
GPU_LOCK_ROOT=/tmp/h1_stage_a_12000_seed17_gpu_locks
FREE_MEMORY_THRESHOLD_MIB=6000
POLL_SECONDS=60

mkdir -p "$OUT/logs" "$OUT/runs" "$GPU_LOCK_ROOT"
for required in "$ADMISSION" "$MANIFEST" "$NORMALIZER" "$SCALES" "$WINDOW" "$PROBE" "$PRETRAINED"; do
  test -f "$required"
done

if [[ ! -f "$TASKS" ]]; then
  {
    printf 'balanced\tdynamic_geopt\t17\n'
    printf 'balanced\tdynamic_scratch\t17\n'
    printf 'raw\tdynamic_geopt\t17\n'
    printf 'raw\tdynamic_scratch\t17\n'
  } > "$TASKS"
fi

echo "$(date -u +%FT%TZ) queue_start total_updates=12000 seed=17 tasks=4" >> "$OUT/status.log"

claim_task() {
  flock "$QUEUE_LOCK" bash -c '
    tasks=$1
    line=$(head -n 1 "$tasks" || true)
    if [[ -n "$line" ]]; then
      tail -n +2 "$tasks" > "${tasks}.next"
      mv "${tasks}.next" "$tasks"
      printf "%s\n" "$line"
    fi
  ' _ "$TASKS"
}

requeue_task() {
  flock "$QUEUE_LOCK" bash -c 'printf "%s\n" "$1" >> "$2"' _ "$1" "$TASKS"
}

wait_free_gpu() {
  while true; do
    while IFS= read -r line; do
      gpu=${line%%,*}
      used=${line##*,}
      used=${used//[!0-9]/}
      if [[ -n "$used" && "$used" -lt "$FREE_MEMORY_THRESHOLD_MIB" ]] \
          && mkdir "$GPU_LOCK_ROOT/gpu_$gpu" 2>/dev/null; then
        printf '%s\n' "$gpu"
        return 0
      fi
    done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader)
    sleep "$POLL_SECONDS"
  done
}

run_task() {
  local loss_mode=$1 model_label=$2 seed=$3 gpu run status initialization model extra=()
  run="$OUT/runs/${loss_mode}_${model_label}/seed_${seed}"
  if [[ "$model_label" == "dynamic_geopt" ]]; then
    initialization=geopt_pretrained
    model=dynamic_transolver
    extra=(--pretrained-checkpoint "$PRETRAINED")
  elif [[ "$model_label" == "dynamic_scratch" ]]; then
    initialization=from_scratch
    model=dynamic_transolver
  else
    echo "$(date -u +%FT%TZ) bad_model $model_label" >> "$OUT/status.log"
    return 2
  fi
  if [[ -s "$run/summary.json" ]] && rg -q '"updates_completed": 12000' "$run/summary.json"; then
    echo "$(date -u +%FT%TZ) skip_existing loss=$loss_mode model=$model_label seed=$seed" >> "$OUT/status.log"
    return 0
  fi
  gpu=$(wait_free_gpu)
  echo "$(date -u +%FT%TZ) start gpu=$gpu loss=$loss_mode model=$model_label seed=$seed" >> "$OUT/status.log"
  set +e
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0_stage_a.py" \
    --manifest "$MANIFEST" --admission-audit "$ADMISSION" --normalizer-path "$NORMALIZER" \
    --wind-loss-scales "$SCALES" --window-manifest "$WINDOW" --probe-manifest "$PROBE" \
    --output-dir "$run" --model "$model" \
    --initialization "$initialization" \
    --points 250000 --subset-seed 20260803 --seed "$seed" --total-updates 12000 \
    --loss-mode "$loss_mode" --u-ref 8 --l-ref 1.82325 --lr 1e-4 --weight-decay 1e-5 \
    --max-grad-norm 1.0 --probe-every 1000 --validation-25-every 1000 \
    --validation-mid-every 1000 --validation-full-every 1000 --final-validation \
    --device cuda "${extra[@]}" \
    > "$OUT/logs/${loss_mode}_${model_label}_seed${seed}.log" 2>&1
  status=$?
  set -e
  rmdir "$GPU_LOCK_ROOT/gpu_$gpu" 2>/dev/null || true
  if [[ "$status" -ne 0 ]]; then
    echo "$(date -u +%FT%TZ) failed gpu=$gpu loss=$loss_mode model=$model_label seed=$seed status=$status" >> "$OUT/status.log"
    requeue_task "$(printf '%s\t%s\t%s' "$loss_mode" "$model_label" "$seed")"
    return 1
  fi
  echo "$(date -u +%FT%TZ) completed gpu=$gpu loss=$loss_mode model=$model_label seed=$seed" >> "$OUT/status.log"
}

worker() {
  local task
  while task=$(claim_task) && [[ -n "$task" ]]; do
    IFS=$'\t' read -r loss_mode model seed <<< "$task"
    run_task "$loss_mode" "$model" "$seed" || true
  done
}

cleanup_locks() {
  find "$GPU_LOCK_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'gpu_*' -exec rmdir {} \; 2>/dev/null || true
}
trap cleanup_locks EXIT

for slot in $(seq 1 4); do
  worker >> "$OUT/logs/queue_worker_$slot.log" 2>&1 &
done
wait
touch "$OUT/QUEUE_FINISHED"
echo "$(date -u +%FT%TZ) queue_finished" >> "$OUT/status.log"
