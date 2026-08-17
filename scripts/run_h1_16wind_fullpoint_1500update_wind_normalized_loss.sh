#!/usr/bin/env bash
# H1 16-wind 1500-update wind-normalized-loss ablation matrix.
#
# The only training change versus the original 1500-update experiment is the
# frozen per-wind loss weight: L_balanced = w_c * L_raw. Everything else uses
# the exact same manifest, normalizer, sampler, optimizer and budget.
#
# Optional two-phase GPU scheduling:
#   GPUS_A workers start immediately, GPUS_B workers wait for WAIT_FOR_MARKER.
# This lets the downsample matrix use GPUs 0-2 first without same-GPU overlap.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1
SCALES=$OUT/train_wind_loss_scales.json
ADMISSION=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/FULLPOINT_DATA_ADMISSION_REPORT.json
MANIFEST=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json
NORMALIZER=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json
PRETRAINED=/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt
TASKS=$OUT/tasks.tsv
LOCK=$OUT/tasks.lock
GPUS_A=${GPUS_A:-"3 4 5 6 7"}
GPUS_B=${GPUS_B:-"0 1 2"}
WAIT_FOR_MARKER=${WAIT_FOR_MARKER:-""}

mkdir -p "$OUT/logs" "$OUT/runs"
test -f "$SCALES"
test -f "$ADMISSION" && test -f "$MANIFEST" && test -f "$NORMALIZER"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  for seed in 17 29 43; do
    printf 'dynamic_geopt\tgeopt_pretrained\t%s\n' "$seed" >> "$TASKS"
    printf 'dynamic_scratch\tfrom_scratch\t%s\n' "$seed" >> "$TASKS"
    printf 'mgn_knn\tfrom_scratch\t%s\n' "$seed" >> "$TASKS"
    printf 'sdf_gns\tfrom_scratch\t%s\n' "$seed" >> "$TASKS"
  done
fi

echo "$(date -u +%FT%TZ) starting_wind_normalized_loss_matrix gpus_a=$GPUS_A gpus_b=$GPUS_B" >> "$OUT/status.log"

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
  local gpu=$1 label=$2 initialization=$3 seed=$4 model run extra=()
  case "$label" in
    dynamic_geopt|dynamic_scratch) model=dynamic_transolver ;;
    mgn_knn|sdf_gns) model=$label ;;
    *) return 2 ;;
  esac
  run=$OUT/runs/$label/seed_$seed
  test -f "$run/summary.json" && return 0
  [[ "$initialization" != geopt_pretrained ]] || extra=(--pretrained-checkpoint "$PRETRAINED")
  echo "$(date -u +%FT%TZ) gpu=$gpu start $label seed=$seed" >> "$OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0.py" \
    --manifest "$MANIFEST" --admission-audit "$ADMISSION" --normalizer-path "$NORMALIZER" \
    --output-dir "$run" --model "$model" --initialization "$initialization" \
    --wind-loss-scales "$SCALES" \
    --points 250000 --subset-seed 20260803 --seed "$seed" \
    --epochs 1500 --steps-per-epoch 1 --min-epochs 1500 --early-stop-patience 1501 \
    --early-stop-smoothing 5 --early-stop-min-relative-improvement 0.0025 \
    --validation-every 100 --validation-one-step-samples 8 --validation-rollout-steps 25 \
    --u-ref 8 --l-ref 1.82325 --lr 1e-4 --weight-decay 1e-5 --max-grad-norm 1.0 \
    --device cuda --skip-final-evaluation "${extra[@]}" > "$OUT/logs/${label}_seed${seed}.log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed $label seed=$seed" >> "$OUT/status.log"
}

worker() {
  local gpu=$1 task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r label initialization seed <<< "$task"
    run_task "$gpu" "$label" "$initialization" "$seed" || {
      echo "$(date -u +%FT%TZ) gpu=$gpu failed $task" >> "$OUT/failures.log"
      printf '%s\n' "$task" >> "$OUT/failed_tasks.tsv"
    }
  done
}

for gpu in $GPUS_A; do
  worker "$gpu" >> "$OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done

if [[ -n "$WAIT_FOR_MARKER" ]]; then
  echo "$(date -u +%FT%TZ) waiting_for_marker=$WAIT_FOR_MARKER before_gpus_b" >> "$OUT/status.log"
  while [[ ! -f "$WAIT_FOR_MARKER" ]]; do sleep 20; done
  echo "$(date -u +%FT%TZ) marker_reached starting_gpus_b=$GPUS_B" >> "$OUT/status.log"
fi

for gpu in $GPUS_B; do
  worker "$gpu" >> "$OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done

wait
touch "$OUT/ALL_WORKERS_FINISHED"
echo "$(date -u +%FT%TZ) all_wind_normalized_loss_workers_finished" >> "$OUT/status.log"
