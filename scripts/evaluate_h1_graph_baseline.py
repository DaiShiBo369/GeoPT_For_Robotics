#!/usr/bin/env python3
"""Evaluate an H1 graph checkpoint with the DynamicTransolver metrics."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.dynamic_cfd import DynamicStateNormalizer
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--processors", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    indices = np.asarray(checkpoint["indices"], dtype=np.int64)
    normalizer = DynamicStateNormalizer.from_dict(checkpoint["normalizer"])
    with h5py.File(args.hdf5, "r") as source:
        frames = int(source["state_raw"].shape[0])
        xyz = np.asarray(source["query_xyz_normalized"][indices], dtype=np.float32)
        loss_weight = np.asarray(source["loss_weight"][indices], dtype=np.float32)
    model = build_graph_model(
        xyz, model=checkpoint["model_name"], k=args.k,
        hidden=args.hidden, processors=args.processors,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    xyz_t = torch.from_numpy(xyz).unsqueeze(0).to(device)
    weight_t = torch.from_numpy(loss_weight).unsqueeze(0).to(device)
    one_step_relative, one_step_mse, persistence_relative = [], [], []
    rollout_relative, rollout_mse, inference_ms = [], [], []
    current = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with h5py.File(args.hdf5, "r") as source, torch.inference_mode():
        for frame in range(frames - 1):
            previous_raw = np.asarray(source["state_raw"][frame, indices], dtype=np.float32)
            target_raw = np.asarray(source["state_raw"][frame + 1, indices], dtype=np.float32)
            previous_mask = np.asarray(source["valid_mask"][frame, indices], dtype=bool) & np.asarray(source["fluid_mask"][frame, indices], dtype=bool)
            target_mask = np.asarray(source["valid_mask"][frame + 1, indices], dtype=bool) & np.asarray(source["fluid_mask"][frame + 1, indices], dtype=bool)
            previous = np.zeros_like(previous_raw)
            target = np.zeros_like(target_raw)
            previous[previous_mask] = normalizer.encode(previous_raw[previous_mask])
            target[target_mask] = normalizer.encode(target_raw[target_mask])
            previous_t = torch.from_numpy(previous).unsqueeze(0).to(device)
            target_t = torch.from_numpy(target).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(target_mask).unsqueeze(0).to(device)
            static_t = torch.from_numpy(np.asarray(source["static_fx"][frame + 1, indices], dtype=np.float32)).unsqueeze(0).to(device)
            boundary_t = torch.from_numpy(np.asarray(source["boundary_feat"][frame, indices], dtype=np.float32)).unsqueeze(0).to(device)

            prediction = model(xyz_t, static_t, previous_t, boundary_t)
            one_step_mse.append(float(weighted_masked_mse(prediction, target_t, mask_t, weight_t)))
            one_step_relative.append(float(weighted_relative_l2(prediction, target_t, mask_t, weight_t).mean()))
            persistence_relative.append(float(weighted_relative_l2(previous_t, target_t, mask_t, weight_t).mean()))

            if current is None:
                current = previous_t
            else:
                current = current * torch.from_numpy(previous_mask).view(1, -1, 1).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            current = model(xyz_t, static_t, current, boundary_t)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_ms.append((time.perf_counter() - started) * 1000.0)
            rollout_mse.append(float(weighted_masked_mse(current, target_t, mask_t, weight_t)))
            rollout_relative.append(float(weighted_relative_l2(current, target_t, mask_t, weight_t).mean()))

    horizons = {str(horizon): rollout_relative[horizon - 1]
                for horizon in (1, 10, 25, 50, 100, frames - 1)}
    payload = {
        "diagnostic_only": True,
        "model": checkpoint["model_name"],
        "points": int(indices.size),
        "transitions": frames - 1,
        "training_note": "checkpoint was trained with mask-only weights before fairness correction",
        "one_step": {
            "mse_mean": float(np.mean(one_step_mse)),
            "relative_l2_mean": float(np.mean(one_step_relative)),
            "relative_l2_p95": float(np.percentile(one_step_relative, 95)),
            "relative_l2_max": float(np.max(one_step_relative)),
        },
        "persistence_one_step_relative_l2_mean": float(np.mean(persistence_relative)),
        "rollout": {
            "mse_mean": float(np.mean(rollout_mse)),
            "relative_l2_mean": float(np.mean(rollout_relative)),
            "relative_l2_p95": float(np.percentile(rollout_relative, 95)),
            "relative_l2_final": float(rollout_relative[-1]),
            "relative_l2_max": float(np.max(rollout_relative)),
            "relative_l2_at_horizon": horizons,
        },
        "inference_ms_mean": float(np.mean(inference_ms)),
        "inference_ms_p95": float(np.percentile(inference_ms, 95)),
        "peak_memory_mib": float(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
