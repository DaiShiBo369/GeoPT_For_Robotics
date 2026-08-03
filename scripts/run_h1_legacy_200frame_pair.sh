#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_legacy_200frame_overfit_v1
DATA="$ROOT/data/h1_legacy_t005_t1000_30000.h5"
PYTHON=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
MATPLOTLIB_DIR=/tmp/matplotlib-geopt-sequence

run_training() {
    local label=$1
    local gpu=$2
    local initialization=$3
    local points=$4
    local output="$ROOT/$label"

    mkdir -p "$output"
    if [[ -s "$output/summary.json" ]]; then
        echo "[$label] summary exists; skipping"
        return
    fi
    echo "[$label] starting on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" MPLCONFIGDIR="$MATPLOTLIB_DIR" "$PYTHON" \
        scripts/run_dynamic_cfd_sequence_overfit.py \
        --hdf5 "$DATA" \
        --output-dir "$output" \
        --points "$points" \
        --initialization "$initialization" \
        --seed 17 \
        --epochs 300 \
        --device cuda \
        > "$output/run.log" 2>&1
    echo "[$label] complete"
}

run_training geopt_8192_seed17 2 geopt_pretrained 8192 &
geopt_pid=$!
run_training scratch_8192_seed17 3 from_scratch 8192 &
scratch_pid=$!

wait "$geopt_pid"
wait "$scratch_pid"

comparison_8192="$ROOT/comparison_8192"
"$PYTHON" scripts/report_dynamic_cfd_sequence_overfit.py \
    --run "geopt_8192=$ROOT/geopt_8192_seed17" \
    --run "scratch_8192=$ROOT/scratch_8192_seed17" \
    --output-dir "$comparison_8192" \
    > "$comparison_8192.log" 2>&1

winner=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner"])' "$comparison_8192/selection.json")
case "$winner" in
    geopt_8192)
        winner_initialization=geopt_pretrained
        winner_label=geopt_30000_seed17
        ;;
    scratch_8192)
        winner_initialization=from_scratch
        winner_label=scratch_30000_seed17
        ;;
    *)
        echo "Unknown winner: $winner" >&2
        exit 1
        ;;
esac

run_training "$winner_label" 2 "$winner_initialization" 30000

final_report="$ROOT/final_comparison"
"$PYTHON" scripts/report_dynamic_cfd_sequence_overfit.py \
    --run "geopt_8192=$ROOT/geopt_8192_seed17" \
    --run "scratch_8192=$ROOT/scratch_8192_seed17" \
    --run "winner_30000=$ROOT/$winner_label" \
    --output-dir "$final_report" \
    > "$final_report.log" 2>&1

touch "$ROOT/PIPELINE_COMPLETE"
echo "Complete: $final_report/SEQUENCE_OVERFIT_COMPARISON_ZH.md"
