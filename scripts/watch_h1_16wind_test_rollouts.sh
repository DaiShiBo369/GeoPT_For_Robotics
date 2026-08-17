#!/usr/bin/env bash
# Wait for the deferred test queue and generate plots only after all 24 runs succeed.
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
QUEUE=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_deferred_test_rollouts_20260816
ROOT_1500=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1
ROOT_500=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_500update_full_v1
REPORT_DIR=$ROOT/docs/h1_16wind_test_long_rollout_20260816

while true; do
  completed=$(find "$ROOT_1500" "$ROOT_500" -name final_evaluation.json -type f | wc -l)
  [[ "$completed" -eq 24 ]] && break
  sleep 60
done
if [[ -s "$QUEUE/failed_tasks.tsv" ]]; then
  echo "rollout queue finished with failed tasks; refusing to aggregate" >&2
  exit 1
fi
MPLCONFIGDIR=/tmp/matplotlib-h1-test-rollout "$PY" \
  "$ROOT/scripts/summarize_h1_16wind_test_rollouts.py" \
  --output-dir "$REPORT_DIR" > "$QUEUE/postprocess.log" 2>&1
touch "$QUEUE/REPORT_COMPLETE"
