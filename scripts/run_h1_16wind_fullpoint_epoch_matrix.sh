#!/usr/bin/env bash
# Resumable 48-run matrix: 4 models x 4 maximum-epoch budgets x 3 seeds.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1
ADMISSION=$OUT/admission/FULLPOINT_DATA_ADMISSION_REPORT.json
MANIFEST=$OUT/admission/clean_manifest.json
NORMALIZER=$OUT/admission/train_only_normalizer_250k.json
TASKS=$OUT/matrix_tasks.tsv
LOCK=$OUT/matrix_tasks.lock
PRETRAINED=/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt

mkdir -p "$OUT/logs" "$OUT/runs"
test -f "$ADMISSION"
test -f "$MANIFEST"
test -f "$NORMALIZER"

if [[ ! -f "$TASKS" ]]; then
  : > "$TASKS"
  # Small budgets are deliberately first so every model has early paired results.
  for budget in 200 500 1000 1500; do
    for seed in 17 29 43; do
      printf 'dynamic_geopt\tgeopt_pretrained\t%s\t%s\n' "$seed" "$budget" >> "$TASKS"
      printf 'dynamic_scratch\tfrom_scratch\t%s\t%s\n' "$seed" "$budget" >> "$TASKS"
      printf 'mgn_knn\tfrom_scratch\t%s\t%s\n' "$seed" "$budget" >> "$TASKS"
      printf 'sdf_gns\tfrom_scratch\t%s\t%s\n' "$seed" "$budget" >> "$TASKS"
    done
  done
fi

settings_for_budget() {
  case "$1" in
    200)  echo '150 50 3 10' ;;
    500)  echo '375 125 5 20' ;;
    1000) echo '750 250 5 25' ;;
    1500) echo '1125 375 7 25' ;;
    *) echo "unknown budget: $1" >&2; return 1 ;;
  esac
}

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
  local gpu=$1 label=$2 initialization=$3 seed=$4 budget=$5
  local model run min_epochs patience smoothing validation_every extra=()
  case "$label" in
    dynamic_geopt) model=dynamic_transolver ;;
    dynamic_scratch) model=dynamic_transolver ;;
    mgn_knn|sdf_gns) model=$label ;;
    *) echo "unknown label: $label" >&2; return 2 ;;
  esac
  read -r min_epochs patience smoothing validation_every <<< "$(settings_for_budget "$budget")"
  run=$OUT/runs/${label}/seed_${seed}/max_${budget}
  if [[ -f "$run/summary.json" ]]; then
    echo "$(date -u +%FT%TZ) gpu=$gpu skip_completed $label seed=$seed max=$budget" >> "$OUT/matrix_status.log"
    return 0
  fi
  if [[ "$initialization" == geopt_pretrained ]]; then
    extra=(--pretrained-checkpoint "$PRETRAINED")
  fi
  echo "$(date -u +%FT%TZ) gpu=$gpu start $label seed=$seed max=$budget" >> "$OUT/matrix_status.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0.py" \
    --manifest "$MANIFEST" --admission-audit "$ADMISSION" --normalizer-path "$NORMALIZER" \
    --output-dir "$run" --model "$model" --initialization "$initialization" \
    --points 250000 --subset-seed 20260803 --seed "$seed" \
    --epochs "$budget" --min-epochs "$min_epochs" --early-stop-patience "$patience" \
    --early-stop-smoothing "$smoothing" --early-stop-min-relative-improvement 0.0025 \
    --validation-every "$validation_every" --validation-rollout-steps 100 --steps-per-epoch 12 \
    --u-ref 8 --l-ref 1.82325 --lr 1e-4 --weight-decay 1e-5 --max-grad-norm 1.0 \
    --device cuda "${extra[@]}" \
    > "$OUT/logs/${label}_seed${seed}_max${budget}.log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed $label seed=$seed max=$budget" >> "$OUT/matrix_status.log"
}

worker() {
  local gpu=$1 task
  while task=$(claim_task); [[ -n "$task" ]]; do
    IFS=$'\t' read -r label initialization seed budget <<< "$task"
    if ! run_task "$gpu" "$label" "$initialization" "$seed" "$budget"; then
      echo "$(date -u +%FT%TZ) gpu=$gpu FAILED $task" >> "$OUT/matrix_failures.log"
    fi
  done
}

if [[ "${1:-}" == worker ]]; then
  worker "$2"
  exit 0
fi

for gpu in 0 1 2 3 4 5 6 7; do
  "$0" worker "$gpu" >> "$OUT/logs/worker_gpu${gpu}.log" 2>&1 &
done
wait
touch "$OUT/MATRIX_ALL_WORKERS_FINISHED"
