#!/usr/bin/env bash
# Deferred 199-step test rollouts for the wind-normalized-loss and downsample
# matrices. Training must be complete before this phase starts.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
EVAL_OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_background_evaluation_20260816
MANIFEST=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json
NORMALIZER=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json
NORM_ROOT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1
DS_ROOT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_transolver_mgn_param_match_1500update_v1
PERSISTENCE_CACHE=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_deferred_test_rollouts_20260816/persistence_full_cycle_rollout.json
EARLY_EQUALPARAM_OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_fair_comparison_30k_equalparam_200e_v1
TASKS=$EVAL_OUT/tasks.tsv
LOCK=$EVAL_OUT/tasks.lock
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}

mkdir -p "$EVAL_OUT/logs"
test -f "$MANIFEST" && test -f "$NORMALIZER" && test -f "$PERSISTENCE_CACHE"

echo "$(date -u +%FT%TZ) waiting_for_early_30k_equalparam_experiment" >> "$EVAL_OUT/status.log"
while [[ ! -f "$EARLY_EQUALPARAM_OUT/ALL_WORKERS_FINISHED" && ! -f "$EARLY_EQUALPARAM_OUT/FAILED" ]]; do
  sleep 60
done
echo "$(date -u +%FT%TZ) early_30k_equalparam_gate_reached" >> "$EVAL_OUT/status.log"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  for model in dynamic_geopt dynamic_scratch mgn_knn sdf_gns; do
    for seed in 17 29 43; do
      printf 'normalized\t%s\t%s\n' "$model" "$seed" >> "$TASKS"
    done
  done
  for seed in 17 29 43; do
    printf 'downsample\tdynamic_scratch_param_matched\t%s\n' "$seed" >> "$TASKS"
  done
fi

echo "$(date -u +%FT%TZ) starting_background_evaluation gpus=$GPUS" >> "$EVAL_OUT/status.log"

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
  local gpu=$1 matrix=$2 model=$3 seed=$4 root run log
  if [[ "$matrix" == normalized ]]; then root=$NORM_ROOT; else root=$DS_ROOT; fi
  run=$root/runs/$model/seed_$seed
  log=$EVAL_OUT/logs/${matrix}_${model}_seed${seed}.log
  test -f "$run/final_evaluation.json" && return 0
  echo "$(date -u +%FT%TZ) gpu=$gpu start $matrix $model seed=$seed" >> "$EVAL_OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 "$PY" \
    "$ROOT/scripts/evaluate_h1_16wind_checkpoint.py" \
    --run-dir "$run" --manifest "$MANIFEST" --normalizer "$NORMALIZER" \
    --persistence-cache "$PERSISTENCE_CACHE" \
    --device cuda --rollout-only > "$log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed $matrix $model seed=$seed" >> "$EVAL_OUT/status.log"
}

worker() {
  local gpu=$1 task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r matrix model seed <<< "$task"
    run_task "$gpu" "$matrix" "$model" "$seed" || {
      echo "$(date -u +%FT%TZ) gpu=$gpu failed $task" >> "$EVAL_OUT/failures.log"
      printf '%s\n' "$task" >> "$EVAL_OUT/failed_tasks.tsv"
    }
  done
}

for gpu in $GPUS; do
  worker "$gpu" >> "$EVAL_OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done
wait
touch "$EVAL_OUT/ALL_WORKERS_FINISHED"
echo "$(date -u +%FT%TZ) all_evaluation_workers_finished" >> "$EVAL_OUT/status.log"
