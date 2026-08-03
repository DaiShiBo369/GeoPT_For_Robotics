#!/usr/bin/env bash
set -euo pipefail

workspace="/essfs10/daishibo/workspaces/geopt-dynamic-cfd"
test_python="${TEST_PYTHON_BIN:-/Node10_nvme/iat2/miniconda3/envs/py311/bin/python}"
smoke_python="${SMOKE_PYTHON_BIN:-/Node10_nvme/iat2/miniconda3/envs/direct3d/bin/python}"
checkpoint="/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt"
run_root="${1:-/essfs10/daishibo/data/geopt_dynamic_cfd_runs/20260802_v0_code_validation}"
gpu_id="${GPU_ID:-0}"
device="${DEVICE:-cuda}"

mkdir -p "$run_root"
cd "$workspace"

date -u +%FT%TZ > "$run_root/started_at.txt"
printf 'running\n' > "$run_root/status.txt"

if ! PYTHONPATH=. "$test_python" -m unittest discover -v \
    > "$run_root/unit_tests.log" 2>&1; then
    printf 'failed_unit_tests\n' > "$run_root/status.txt"
    exit 1
fi

if ! CUDA_VISIBLE_DEVICES="$gpu_id" "$smoke_python" scripts/smoke_dynamic_transolver_v0.py \
    --checkpoint "$checkpoint" \
    --device "$device" \
    --points 4096 \
    --output "$run_root/model_${device}_smoke.json" \
    > "$run_root/model_${device}_smoke.log" 2>&1; then
    printf 'failed_model_smoke\n' > "$run_root/status.txt"
    exit 1
fi

printf 'passed\n' > "$run_root/status.txt"
date -u +%FT%TZ > "$run_root/completed_at.txt"
