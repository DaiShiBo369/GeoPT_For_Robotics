#!/usr/bin/env bash
# Early-H1 30k equal-parameter DynamicTransolver comparison, same protocol as
# h1_fair_comparison_30k_delayed_es_v1.
#
# Arms:
#   dynamic_scratch_equalparam : 255,284-parameter DynamicTransolver, scratch
#   dynamic_geopt_truncated    : same architecture, prefix-truncated GeoPT init
#
# The truncated arm is a GeoPT-DERIVED initialization (first 64 channels, first
# 4 heads, first 18 slices), not a strict GeoPT transplant. It is labeled as
# such in every summary and report.
#
# GPU scheduling: waits for the background normalized-loss and downsample
# matrices to finish, then uses all eight GPUs. The deferred-evaluation phase
# of that background job waits for this experiment before starting.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
HDF5=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_cellcenter_30k_1000e_v1/data/h1_t005_t1000_cellcenter_30000.h5
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_fair_comparison_30k_equalparam_200e_v1
NORM_DONE=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1/ALL_WORKERS_FINISHED
DS_DONE=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_transolver_mgn_param_match_1500update_v1/ALL_WORKERS_FINISHED
TASKS=$OUT/tasks.tsv
LOCK=$OUT/tasks.lock
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}

mkdir -p "$OUT/logs"
test -f "$HDF5"

echo "$(date -u +%FT%TZ) waiting_for_background_main_matrices" >> "$OUT/status.log"
while [[ ! -f "$NORM_DONE" || ! -f "$DS_DONE" ]]; do sleep 60; done
echo "$(date -u +%FT%TZ) main_matrices_done starting_equalparam_30k gpus=$GPUS" >> "$OUT/status.log"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  for seed in 17 29 43; do
    printf 'dynamic_scratch_equalparam\t%s\n' "$seed" >> "$TASKS"
    printf 'dynamic_geopt_truncated\t%s\n' "$seed" >> "$TASKS"
  done
fi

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
  local gpu=$1 label=$2 seed=$3 run init_mode extra=()
  run=$OUT/$label/seed_$seed
  test -s "$run/summary.json" && return 0
  if [[ "$label" == dynamic_geopt_truncated ]]; then
    init_mode=truncated
    extra=(--model dynamic_geopt --geopt-init-mode "$init_mode")
  else
    extra=(--model dynamic_scratch)
  fi
  echo "$(date -u +%FT%TZ) gpu=$gpu start $label seed=$seed" >> "$OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/run_h1_fair_comparison.py" \
    --hdf5 "$HDF5" --output "$run" "${extra[@]}" \
    --hidden-dim 64 --layers 8 --heads 4 --slices 18 \
    --points 30000 --epochs 200 --min-epochs 120 --patience 50 \
    --lr 2e-4 --weight-decay 0 --max-grad-norm 1 --seed "$seed" --device cuda \
    > "$OUT/logs/${label}_seed${seed}.log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed $label seed=$seed" >> "$OUT/status.log"
}

worker() {
  local gpu=$1 task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r label seed <<< "$task"
    run_task "$gpu" "$label" "$seed" || {
      echo "$(date -u +%FT%TZ) gpu=$gpu failed $task" >> "$OUT/failures.log"
      printf '%s\n' "$task" >> "$OUT/failed_tasks.tsv"
    }
  done
}

for gpu in $GPUS; do
  worker "$gpu" >> "$OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done
wait

completed=0
for label in dynamic_scratch_equalparam dynamic_geopt_truncated; do
  for seed in 17 29 43; do
    [[ -s "$OUT/$label/seed_$seed/summary.json" ]] && completed=$((completed + 1))
  done
done
echo "$(date -u +%FT%TZ) training_complete completed_runs=$completed/6" >> "$OUT/status.log"
if [[ $completed -eq 6 ]]; then
  touch "$OUT/ALL_WORKERS_FINISHED"
  "$PY" "$ROOT/scripts/report_h1_fair_30k_equalparam.py" \
    --run-root "$OUT" \
    --reference-root /essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_fair_comparison_30k_delayed_es_v1 \
    --output-dir "$OUT/report" > "$OUT/report.log" 2>&1 || {
      echo "$(date -u +%FT%TZ) report_failed" >> "$OUT/status.log"
      touch "$OUT/REPORT_FAILED"
    }
else
  touch "$OUT/FAILED"
fi
echo "$(date -u +%FT%TZ) launcher_finished" >> "$OUT/status.log"
