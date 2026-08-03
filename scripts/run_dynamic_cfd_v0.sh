#!/usr/bin/env bash
set -euo pipefail

workspace="/essfs10/daishibo/workspaces/geopt-dynamic-cfd"
python_bin="${PYTHON_BIN:-/Node10_nvme/iat2/miniconda3/envs/py311/bin/python}"
manifest="${1:?usage: run_dynamic_cfd_v0.sh MANIFEST RUN_ROOT INITIALIZATION SEED [POINTS]}"
run_root="${2:?missing RUN_ROOT}"
initialization="${3:?missing INITIALIZATION}"
seed="${4:?missing SEED}"
points="${5:-70000}"

cd "$workspace"
exec "$python_bin" scripts/train_dynamic_cfd_v0.py \
  --manifest "$manifest" \
  --formal-config configs/h1_g1_dynamic_v0.yaml \
  --output-dir "$run_root/$initialization/seed_$seed" \
  --initialization "$initialization" \
  --seed "$seed" \
  --points "$points" \
  --batch-size 1 \
  --hidden-dim 256 \
  --layers 8 \
  --heads 8 \
  --slices 32 \
  --mlp-ratio 2 \
  --gradient-checkpointing \
  --lr 1e-4 \
  --epochs 400 \
  --early-stop-patience 60 \
  --validation-rollout-steps 100 \
  --max-grad-norm 1.0 \
  --pretrained-checkpoint /essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt
