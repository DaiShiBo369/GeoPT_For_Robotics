#!/usr/bin/env bash
# Unattended orchestrator: normalized-loss + downsample training, then deferred
# test rollouts. Designed to run inside a detached tmux session so closing the
# terminal does not interrupt it.
#
# Expected inputs before launch:
#   - train_wind_loss_scales.json generated and verified
#   - a GPU smoke test passed (marker created by the launcher)
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
SUPERVISOR=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_background_supervisor_20260816
DS_OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_transolver_mgn_param_match_1500update_v1
NORM_OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_wind_normalized_loss_v1
SMOKE_MARKER=$NORM_OUT/SMOKE_TEST_PASSED

mkdir -p "$SUPERVISOR"
test -f "$SMOKE_MARKER" || {
  echo "$(date -u +%FT%TZ) missing smoke marker $SMOKE_MARKER; refusing to start" >> "$SUPERVISOR/status.log"
  exit 3
}

echo "$(date -u +%FT%TZ) supervisor_start" >> "$SUPERVISOR/status.log"

WAIT_FOR_MARKER=$DS_OUT/ALL_WORKERS_FINISHED \
GPUS_A="3 4 5 6 7" \
GPUS_B="0 1 2" \
bash "$ROOT/scripts/run_h1_16wind_fullpoint_1500update_wind_normalized_loss.sh" \
  > "$SUPERVISOR/normalized_training.log" 2>&1 &
NORM_PID=$!

bash "$ROOT/scripts/run_h1_16wind_transolver_mgn_param_match_1500update.sh" \
  > "$SUPERVISOR/downsample_training.log" 2>&1 &
DS_PID=$!

norm_status=0
ds_status=0
wait "$NORM_PID" || norm_status=$?
wait "$DS_PID" || ds_status=$?
echo "$(date -u +%FT%TZ) training_done norm_status=$norm_status downsample_status=$ds_status" >> "$SUPERVISOR/status.log"

if [[ $norm_status -eq 0 && $ds_status -eq 0 ]]; then
  touch "$SUPERVISOR/ALL_TRAINING_FINISHED"
  echo "$(date -u +%FT%TZ) starting_deferred_evaluation" >> "$SUPERVISOR/status.log"
  bash "$ROOT/scripts/run_h1_16wind_background_evaluation.sh" \
    > "$SUPERVISOR/evaluation.log" 2>&1 || {
      echo "$(date -u +%FT%TZ) evaluation phase failed" >> "$SUPERVISOR/status.log"
      touch "$SUPERVISOR/EVALUATION_FAILED"
      exit 4
    }
  touch "$SUPERVISOR/ALL_EVALUATION_FINISHED"
  echo "$(date -u +%FT%TZ) supervisor_complete" >> "$SUPERVISOR/status.log"
else
  touch "$SUPERVISOR/TRAINING_FAILED"
  echo "$(date -u +%FT%TZ) supervisor_stopped_before_evaluation" >> "$SUPERVISOR/status.log"
  exit 5
fi
