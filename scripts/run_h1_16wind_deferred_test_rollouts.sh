#!/usr/bin/env bash
# Evaluate all completed 500/1500-update best checkpoints on four 199-step test winds.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_deferred_test_rollouts_20260816
MANIFEST=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json
NORMALIZER=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json
ROOT_1500=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1
ROOT_500=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_500update_full_v1
TASKS=$OUT/tasks.tsv
LOCK=$OUT/tasks.lock
GPUS=${GPUS:-"0 1 2 3"}

mkdir -p "$OUT/logs"
test -f "$ROOT_1500/ALL_WORKERS_FINISHED" && test -f "$ROOT_500/ALL_WORKERS_FINISHED"
test -f "$MANIFEST" && test -f "$NORMALIZER"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  for budget in 1500 500; do
    for model in dynamic_geopt dynamic_scratch mgn_knn sdf_gns; do
      for seed in 17 29 43; do
        printf '%s\t%s\t%s\n' "$budget" "$model" "$seed" >> "$TASKS"
      done
    done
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
  local gpu=$1 budget=$2 model=$3 seed=$4 run log source_root
  if [[ "$budget" == 1500 ]]; then source_root=$ROOT_1500; else source_root=$ROOT_500; fi
  run=$source_root/runs/$model/seed_$seed
  log=$OUT/logs/${budget}_${model}_seed${seed}.log
  if [[ -f "$run/final_evaluation.json" ]]; then
    echo "$(date -u +%FT%TZ) skip completed budget=$budget model=$model seed=$seed" >> "$OUT/status.log"
    return 0
  fi
  echo "$(date -u +%FT%TZ) gpu=$gpu start budget=$budget model=$model seed=$seed" >> "$OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 "$PY" \
    "$ROOT/scripts/evaluate_h1_16wind_checkpoint.py" \
    --run-dir "$run" --manifest "$MANIFEST" --normalizer "$NORMALIZER" \
    --device cuda --rollout-only > "$log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed budget=$budget model=$model seed=$seed" >> "$OUT/status.log"
}

worker() {
  local gpu=$1 task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r budget model seed <<< "$task"
    run_task "$gpu" "$budget" "$model" "$seed" || {
      echo "$(date -u +%FT%TZ) gpu=$gpu failed $task" >> "$OUT/failures.log"
      printf '%s\n' "$task" >> "$OUT/failed_tasks.tsv"
    }
  done
}

echo "$(date -u +%FT%TZ) starting deferred test rollouts gpus=$GPUS" >> "$OUT/status.log"
for gpu in $GPUS; do
  worker "$gpu" >> "$OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done
wait
touch "$OUT/ALL_WORKERS_FINISHED"
echo "$(date -u +%FT%TZ) all workers finished" >> "$OUT/status.log"
