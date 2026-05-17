#!/usr/bin/env bash

python run.py \
  --task IPC \
  --loader IPC \
  --data_path data_ipc/dev/processed_11d/cybertetic_hands_affine_parts_selfcontact_210f \
  --space_dim 3 \
  --fun_dim 11 \
  --out_dim 3 \
  --geotype unstructured \
  --model Transolver \
  --n_hidden 256 \
  --n_layers 8 \
  --n_heads 8 \
  --mlp_ratio 2 \
  --slice_num 32 \
  --batch-size 1 \
  --num_points 100000 \
  --full_mesh_batch_size 1 \
  --ntrain 180 \
  --ntest 29 \
  --finetune 1 \
  --finetune_name GeoPT_8layers \
  --save_name ipc_geopt_finetune
