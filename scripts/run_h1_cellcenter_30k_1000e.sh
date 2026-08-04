#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_cellcenter_30k_1000e_v1
DATA="$ROOT/data/h1_t005_t1000_cellcenter_30000.h5"
RUN="$ROOT/geopt_30000_seed17_1000e"
PYTHON=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python

mkdir -p "$ROOT/data" "$RUN"

if [[ ! -s "$DATA" ]]; then
    "$PYTHON" scripts/export_h1_legacy_overfit.py \
        --output "$DATA" \
        --start-ms 5 \
        --end-ms 1000 \
        --stride-ms 5 \
        --points 30000 \
        --nested-subset-points 8192 \
        --seed 20260803 \
        --max-export-speed 5 \
        > "$ROOT/export.log" 2>&1
fi

if [[ ! -s "$RUN/summary.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/matplotlib-geopt-cellcenter \
        "$PYTHON" scripts/run_dynamic_cfd_sequence_overfit.py \
        --hdf5 "$DATA" \
        --output-dir "$RUN" \
        --points 30000 \
        --initialization geopt_pretrained \
        --seed 17 \
        --epochs 1000 \
        --lr 5e-4 \
        --min-lr 5e-5 \
        --warmup-epochs 5 \
        --no-stop-on-pass \
        --device cuda \
        > "$RUN/run.log" 2>&1
fi

"$PYTHON" scripts/report_dynamic_cfd_sequence_overfit.py \
    --run "geopt_cellcenter_30000_1000e=$RUN" \
    --output-dir "$ROOT/report" \
    > "$ROOT/report.log" 2>&1

touch "$ROOT/PIPELINE_COMPLETE"
