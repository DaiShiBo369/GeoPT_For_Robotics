#!/usr/bin/env bash
set -euo pipefail

TRACK=${1:?usage: run_h1_background_track.sh autotune|mgn|sdf GPU}
GPU=${2:?usage: run_h1_background_track.sh autotune|mgn|sdf GPU}
REPO=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e
DATA=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_cellcenter_30k_1000e_v1/data/h1_t005_t1000_cellcenter_30000.h5
ROOT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs
PYTHON=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python

cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU"

case "$TRACK" in
  autotune)
    SMOKE="$ROOT/h1_autotune_smoke_v2"
    PILOT="$ROOT/h1_autotune_8192_v1"
    mkdir -p "$SMOKE" "$PILOT"
    if [[ ! -s "$SMOKE/study_summary.json" ]]; then
      "$PYTHON" scripts/autotune_dynamic_cfd.py \
        --hdf5 "$DATA" --output-dir "$SMOKE" --n-trials 1 --epochs 1 \
        --points 8192 --device cuda --storage "$SMOKE/study.db"
    fi
    if [[ ! -s "$PILOT/study_summary.json" ]]; then
      "$PYTHON" scripts/autotune_dynamic_cfd.py \
        --hdf5 "$DATA" --output-dir "$PILOT" --n-trials 16 --epochs 30 \
        --points 8192 --device cuda --storage "$PILOT/study.db"
    fi
    touch "$PILOT/PIPELINE_COMPLETE"
    ;;
  mgn|sdf)
    if [[ "$TRACK" == mgn ]]; then
      MODEL=mgn_knn
    else
      MODEL=sdf_gns
    fi
    SMOKE="$ROOT/h1_graph_${TRACK}_smoke_v2"
    PILOT="$ROOT/h1_graph_${TRACK}_4096_20e_v1"
    mkdir -p "$SMOKE" "$PILOT"
    if [[ ! -s "$SMOKE/checkpoint.pt" ]]; then
      "$PYTHON" scripts/train_h1_graph_baseline.py \
        --hdf5 "$DATA" --model "$MODEL" --points 512 --epochs 2 \
        --max-transitions 5 --device cuda --output "$SMOKE"
    fi
    if [[ ! -s "$PILOT/checkpoint.pt" ]]; then
      "$PYTHON" scripts/train_h1_graph_baseline.py \
        --hdf5 "$DATA" --model "$MODEL" --points 4096 --epochs 20 \
        --device cuda --output "$PILOT"
    fi
    touch "$PILOT/PIPELINE_COMPLETE"
    ;;
  *)
    echo "unknown track: $TRACK" >&2
    exit 2
    ;;
esac
