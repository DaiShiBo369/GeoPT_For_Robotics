#!/usr/bin/env python3
"""Export one H1 16-wind training-trajectory rollout in the PPT-vis format.

Uses the wind-normalized-loss dynamic_geopt checkpoint, runs a pure 199-step
autoregressive rollout on the full 250k-point bank, and writes the colleague's
rollout_predictions.h5 schema. Only points inside the 3D rendering window are
stored to keep the artifact small.
"""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
)
from models.DynamicTransolver import Model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trajectory-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=250000)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--window", type=float, nargs=6, default=(-0.8, 1.8, -1.0, 1.0, -1.0, 1.0))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=False,
    )
    normalizer = DynamicStateNormalizer.from_dict(
        json.loads(args.normalizer_path.read_text(encoding="utf-8"))
    )
    dataset = DynamicCFDOneStepDataset(
        manifest,
        "train",
        normalizer,
        subset_points=args.points,
        subset_seed=args.subset_seed,
    )
    record = next(
        record
        for record in dataset.records
        if record.trajectory_id == args.trajectory_id
    )
    sample_indices = dataset.sample_indices_for_trajectory(args.trajectory_id)
    if len(sample_indices) != 199:
        raise ValueError(f"expected 199 transitions for {args.trajectory_id}, got {len(sample_indices)}")
    permutation = dataset.point_indices(args.trajectory_id)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    run_manifest = checkpoint["run_manifest"]
    architecture = Namespace(**run_manifest["model"])
    model = Model(architecture)
    model.load_state_dict(checkpoint["model"])
    device = torch.device(args.device)
    model.to(device)
    model.eval()

    x_min, x_max, y_min, y_max, z_min, z_max = args.window
    with h5py.File(record.hdf5_path, "r") as source:
        points_world = np.asarray(source["points_world_m"])[permutation]
        times = np.asarray(source["times"])
        frame_count = int(source["state_raw"].shape[0])
        stored_ids = np.flatnonzero(
            (points_world[:, 0] >= x_min)
            & (points_world[:, 0] <= x_max)
            & (points_world[:, 1] >= y_min)
            & (points_world[:, 1] <= y_max)
            & (points_world[:, 2] >= z_min)
            & (points_world[:, 2] <= z_max)
        )
    if stored_ids.size == 0:
        raise ValueError("rendering window contains no points")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as output:
        stored_count = int(stored_ids.size)
        output.create_dataset("times", data=times)
        output.create_dataset(
            "point_indices",
            data=permutation[stored_ids].astype(np.int64),
        )
        prediction = output.create_dataset(
            "prediction_raw",
            shape=(frame_count, stored_count, normalizer.state_dim),
            dtype=np.float32,
            chunks=(1, stored_count, normalizer.state_dim),
        )
        target = output.create_dataset(
            "target_raw",
            shape=(frame_count, stored_count, normalizer.state_dim),
            dtype=np.float32,
            chunks=(1, stored_count, normalizer.state_dim),
        )
        active = output.create_dataset(
            "active_mask",
            shape=(frame_count, stored_count),
            dtype=bool,
            chunks=(1, stored_count),
        )

        with h5py.File(record.hdf5_path, "r") as source:
            def raw_frame(frame: int, key: str = "state_raw") -> np.ndarray:
                values = np.asarray(source[key][frame], dtype=np.float32)
                return values[permutation]

            def mask_frame(frame: int) -> np.ndarray:
                valid = np.asarray(source["valid_mask"][frame], dtype=bool)
                fluid = np.asarray(source["fluid_mask"][frame], dtype=bool)
                return (valid & fluid)[permutation]

            frame_zero = raw_frame(0)
            frame_zero_mask = mask_frame(0)
            zero = np.zeros_like(frame_zero)
            target[0] = np.where(frame_zero_mask[:, None], frame_zero, zero)[stored_ids]
            prediction[0] = np.where(frame_zero_mask[:, None], frame_zero, zero)[stored_ids]
            active[0] = frame_zero_mask[stored_ids]

            current_state: torch.Tensor | None = None
            for sample_index in sample_indices:
                sample = dataset[sample_index]
                previous_mask = sample["previous_mask"].numpy().astype(bool)
                if current_state is None:
                    current_state = sample["previous_state"].clone()
                else:
                    current_state = current_state * torch.from_numpy(
                        previous_mask.astype(np.float32)[:, None]
                    )
                with torch.no_grad():
                    prediction_normalized = model(
                        sample["query_xyz"].unsqueeze(0).to(device),
                        sample["static_fx"].unsqueeze(0).to(device),
                        current_state.unsqueeze(0).to(device),
                        sample["boundary_feat"].unsqueeze(0).to(device),
                    )[0].cpu().numpy()
                current_state = torch.from_numpy(prediction_normalized)

                loss_mask = sample["loss_mask"].numpy().astype(bool)
                prediction_raw = normalizer.decode(prediction_normalized)
                prediction_raw[~loss_mask] = 0.0
                truth_raw = raw_frame(int(sample["time_index"]) + 1)
                truth_raw[~loss_mask] = 0.0
                target_mask = loss_mask
                frame_index = int(sample["time_index"]) + 1
                prediction[frame_index] = prediction_raw[stored_ids]
                target[frame_index] = truth_raw[stored_ids]
                active[frame_index] = target_mask[stored_ids]
                current_state = torch.from_numpy(prediction_normalized)

    dataset.close()
    print(
        json.dumps(
            {
                "output": str(args.output),
                "trajectory_id": args.trajectory_id,
                "frames": frame_count,
                "stored_points": stored_count,
                "full_points": args.points,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
