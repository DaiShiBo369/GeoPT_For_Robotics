#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$ROOT/configs/h1_a1mm_16wind.yaml"
RUN_ROOT="/essfs10/daishibo/data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2"
PYTHON="/Node10_nvme/iat2/miniconda3/envs/direct3d/bin/python"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="/tmp/matplotlib-transolver-scratch"
export XDG_CACHE_HOME="/tmp"

cd "$ROOT"
test -f "$RUN_ROOT/CFD_DATASET_COMPLETE"

gpu="${CUDA_VISIBLE_DEVICES:-}"
while [[ -z "$gpu" ]]; do
    gpu="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null \
        | awk -F, '$2 + 0 < 10000 {gsub(/ /, "", $1); print $1; exit}')"
    [[ -n "$gpu" ]] || sleep 300
done
export CUDA_VISIBLE_DEVICES="$gpu"

mkdir -p "$RUN_ROOT/experiments/transolver_scratch"
{
    printf 'branch=%s\n' "$(git branch --show-current)"
    printf 'commit=%s\n' "$(git rev-parse HEAD)"
    printf 'started_at=%s\n' "$(date -u +%FT%TZ)"
    printf 'gpu=%s\n' "$gpu"
    printf 'initialization=scratch\n'
    printf 'seed=17\n'
} > "$RUN_ROOT/experiments/transolver_scratch/run_metadata.txt"

"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" train \
    --task volume --initialization scratch --seed 17 \
    > "$RUN_ROOT/train_volume_scratch_seed17.stdout.log" 2>&1
"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" evaluate \
    --task volume --initialization scratch --seed 17 \
    > "$RUN_ROOT/evaluate_volume_scratch_seed17.stdout.log" 2>&1
"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" plot-error-map \
    --task volume --initialization scratch --seed 17 \
    > "$RUN_ROOT/error_map_scratch_2d.stdout.log" 2>&1
"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" plot-error-map-3d \
    --initialization scratch --seed 17 \
    > "$RUN_ROOT/error_map_scratch_3d.stdout.log" 2>&1
"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" report \
    > "$RUN_ROOT/report_with_scratch.stdout.log" 2>&1

date -u +%FT%TZ > "$RUN_ROOT/TRANSOLVER_SCRATCH_COMPLETE"
