#!/usr/bin/env bash
# Main comparison: 1,500 full-point optimizer updates per run, fixed length.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1
WAIT_FOR=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_200update_underfit_v2/ALL_WORKERS_FINISHED
RELEASE_FOR_1500=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_200update_underfit_v2/RELEASE_GPU_FOR_1500
ADMISSION=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/FULLPOINT_DATA_ADMISSION_REPORT.json
MANIFEST=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json
NORMALIZER=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json
PRETRAINED=/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt
TASKS=$OUT/tasks.tsv
LOCK=$OUT/tasks.lock

mkdir -p "$OUT/logs" "$OUT/runs"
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

echo "$(date -u +%FT%TZ) waiting_for_200update_matrix" >> "$OUT/status.log"
while [[ ! -f "$WAIT_FOR" && ! -f "$RELEASE_FOR_1500" ]]; do sleep 120; done
echo "$(date -u +%FT%TZ) starting_1500update_matrix" >> "$OUT/status.log"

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
    run_task "$gpu" "$label" "$initialization" "$seed" || \
      echo "$(date -u +%FT%TZ) gpu=$gpu failed $task" >> "$OUT/failures.log"
  done
}

for gpu in 0 1 2 3 4 5 6 7; do
  worker "$gpu" >> "$OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done
wait
touch "$OUT/ALL_WORKERS_FINISHED"
