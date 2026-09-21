#!/usr/bin/env bash
# H1 16-wind multistage protocol Stage A: no-replacement windows + wind-balanced
# one-step teacher forcing, 3000 updates. Pilot runs first; formal matrix starts
# only after the pilot passes the automated gate.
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
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}

mkdir -p "$OUT/logs"
test -f "$STAGE0/stage_a_window_manifest.json" && test -f "$STAGE0/stage_a_train_probe_manifest.json"
test -f "$ADMISSION" && test -f "$MANIFEST" && test -f "$NORMALIZER" && test -f "$SCALES"

pilot_tasks=$OUT/pilot_tasks.tsv
formal_tasks=$OUT/tasks.tsv
lock=$OUT/tasks.lock

if [[ ! -f "$pilot_tasks" ]]; then
  : > "$pilot_tasks"
  printf 'pilot\tdynamic_geopt\t17\n' >> "$pilot_tasks"
  printf 'pilot\tdynamic_scratch\t17\n' >> "$pilot_tasks"
fi

claim_task() {
  local tasks=$1
  flock "$lock" bash -c '
    tasks=$1
    line=$(head -n 1 "$tasks" || true)
    if [[ -n "$line" ]]; then
      tail -n +2 "$tasks" > "${tasks}.next"
      mv "${tasks}.next" "$tasks"
      printf "%s\n" "$line"
    fi
  ' _ "$tasks"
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
  if [[ "$scope" == pilot ]]; then
    run=$OUT/pilot/$label/seed_$seed
  else
    run=$OUT/runs/$label/seed_$seed
  fi
  test -f "$run/summary.json" && return 0
  echo "$(date -u +%FT%TZ) gpu=$gpu start $scope $label seed=$seed" >> "$OUT/status.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0_stage_a.py" \
    --manifest "$MANIFEST" --admission-audit "$ADMISSION" --normalizer-path "$NORMALIZER" \
    --wind-loss-scales "$SCALES" --window-manifest "$WINDOW" --probe-manifest "$PROBE" \
    --output-dir "$run" --model "$model" --initialization "$initialization" \
    --points 250000 --subset-seed 20260803 --seed "$seed" \
    --total-updates 3000 \
    --u-ref 8 --l-ref 1.82325 --lr 1e-4 --weight-decay 1e-5 --max-grad-norm 1.0 \
    --device cuda "${extra[@]}" > "$OUT/logs/${scope}_${label}_seed${seed}.log" 2>&1
  echo "$(date -u +%FT%TZ) gpu=$gpu completed $scope $label seed=$seed" >> "$OUT/status.log"
}

worker() {
  local gpu=$1 tasks=$2 scope=$3 task
  while task=$(claim_task "$tasks"); [[ -n "$task" ]]; do
    IFS=$'\t' read -r current_scope label seed <<< "$task"
    run_task "$gpu" "$scope" "$label" "$seed" || {
      echo "$(date -u +%FT%TZ) gpu=$gpu failed $task" >> "$OUT/failures.log"
      printf '%s\n' "$task" >> "$OUT/failed_tasks.tsv"
    }
  done
}

echo "$(date -u +%FT%TZ) stage_a_pilot_start gpus=$GPUS" >> "$OUT/status.log"
for gpu in $GPUS; do
  worker "$gpu" "$pilot_tasks" pilot >> "$OUT/logs/pilot_worker_gpu${gpu}.log" 2>&1 &
done
wait
echo "$(date -u +%FT%TZ) stage_a_pilot_queue_empty" >> "$OUT/status.log"

gate_ok=1
for label in dynamic_geopt dynamic_scratch; do
  summary=$OUT/pilot/$label/seed_17/summary.json
  if [[ ! -f "$summary" ]]; then
    gate_ok=0
    echo "$(date -u +%FT%TZ) gate_missing $summary" >> "$OUT/status.log"
    continue
  fi
  gate=$("$PY" - "$summary" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(d.get("status"), d.get("updates_completed"), d.get("first_pass_coverage_complete"))
EOF
  )
  read -r status updates coverage <<< "$gate"
  if [[ "$status" != stage_a_completed || "$updates" != 3000 || "$coverage" != True ]]; then
    gate_ok=0
    echo "$(date -u +%FT%TZ) gate_failed $label status=$status updates=$updates coverage=$coverage" >> "$OUT/status.log"
  fi
done

if [[ $gate_ok -ne 1 ]]; then
  touch "$OUT/PILOT_FAILED"
  echo "$(date -u +%FT%TZ) stage_a_pilot_failed formal_matrix_not_started" >> "$OUT/status.log"
  exit 3
fi
echo "$(date -u +%FT%TZ) stage_a_pilot_passed" >> "$OUT/status.log"
touch "$OUT/PILOT_PASSED"

if [[ ! -f "$formal_tasks" ]]; then
  : > "$formal_tasks"
  for seed in 17 29 43; do
    printf 'formal\tdynamic_geopt\t%s\n' "$seed" >> "$formal_tasks"
    printf 'formal\tdynamic_scratch\t%s\n' "$seed" >> "$formal_tasks"
    printf 'formal\tmgn_knn\t%s\n' "$seed" >> "$formal_tasks"
    printf 'formal\tsdf_gns\t%s\n' "$seed" >> "$formal_tasks"
  done
fi
echo "$(date -u +%FT%TZ) stage_a_formal_start gpus=$GPUS" >> "$OUT/status.log"
for gpu in $GPUS; do
  worker "$gpu" "$formal_tasks" formal >> "$OUT/logs/formal_worker_gpu${gpu}.log" 2>&1 &
done
wait
touch "$OUT/ALL_WORKERS_FINISHED"
echo "$(date -u +%FT%TZ) stage_a_all_workers_finished" >> "$OUT/status.log"
