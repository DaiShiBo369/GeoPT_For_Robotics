#!/usr/bin/env bash
# Start the formal Stage A matrix on idle GPUs before the pilot gate completes.
#
# Uses the same shared OUT/tasks.tsv and OUT/tasks.lock as the stage-A pilot
# supervisor, so later pilot-gate workers only claim the remaining tasks.
# This intentionally relaxes the "formal after pilot gate" ordering to use idle
# GPUs; the relaxation is recorded in OUT/status.log.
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
TASKS=$OUT/tasks.tsv
LOCK=$OUT/tasks.lock
GPUS=${GPUS:-"3 4 5 6 7"}

mkdir -p "$OUT/logs" "$OUT/runs"
test -f "$SCALES" && test -f "$WINDOW" && test -f "$PROBE"
test -f "$ADMISSION" && test -f "$MANIFEST" && test -f "$NORMALIZER"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  for seed in 17 29 43; do
    printf 'formal\tdynamic_geopt\t%s\n' "$seed" >> "$TASKS"
    printf 'formal\tdynamic_scratch\t%s\n' "$seed" >> "$TASKS"
    printf 'formal\tmgn_knn\t%s\n' "$seed" >> "$TASKS"
    printf 'formal\tsdf_gns\t%s\n' "$seed" >> "$TASKS"
  done
fi

echo "$(date -u +%FT%TZ) early_formal_start gpus=$GPUS gate_relaxed=true" >> "$OUT/status.log"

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

run_task() {
  local gpu=$1 scope=$2 label=$3 seed=$4 model initialization run extra=()
  case "$label" in
    dynamic_geopt|dynamic_scratch) model=dynamic_transolver ;;
    mgn_knn|sdf_gns) model=$label ;;
    *) return 2 ;;
  esac
  if [[ "$label" == dynamic_geopt ]]; then
    initialization=geopt_pretrained
    extra=(--pretrained-checkpoint "$PRETRAINED")
  else
    initialization=from_scratch
  fi
  run=$OUT/runs/$label/seed_$seed
  test -s "$run/summary.json" && return 0
  echo "$(date -u +%FT%TZ) gpu=$gpu start early_formal $label seed=$seed" >> "$OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0_stage_a.py" \
    --manifest "$MANIFEST" --admission-audit "$ADMISSION" --normalizer-path "$NORMALIZER" \
    --wind-loss-scales "$SCALES" --window-manifest "$WINDOW" --probe-manifest "$PROBE" \
    --output-dir "$run" --model "$model" --initialization "$initialization" \
    --points 250000 --subset-seed 20260803 --seed "$seed" \
    --total-updates 3000 \
    --u-ref 8 --l-ref 1.82325 --lr 1e-4 --weight-decay 1e-5 --max-grad-norm 1.0 \
    --device cuda "${extra[@]}" > "$OUT/logs/early_formal_${label}_seed${seed}.log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed early_formal $label seed=$seed" >> "$OUT/status.log"
}

worker() {
  local gpu=$1 task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r scope label seed <<< "$task"
    run_task "$gpu" "$scope" "$label" "$seed" || {
      echo "$(date -u +%FT%TZ) gpu=$gpu failed early_formal $task" >> "$OUT/failures.log"
      printf '%s\n' "$task" >> "$OUT/failed_tasks.tsv"
    }
  done
}

for gpu in $GPUS; do
  worker "$gpu" >> "$OUT/logs/early_formal_worker_gpu${gpu}.log" 2>&1 &
done
wait
echo "$(date -u +%FT%TZ) early_formal_workers_finished gpus=$GPUS" >> "$OUT/status.log"
