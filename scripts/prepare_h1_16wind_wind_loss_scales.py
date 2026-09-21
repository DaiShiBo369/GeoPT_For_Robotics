#!/usr/bin/env python3
"""Generate frozen per-wind loss scales for the H1 16-wind wind-normalized-loss ablation.

For each training wind condition (one train trajectory), the persistence MSE is
evaluated on every accepted transition in the frozen 250k-point normalized space:

    P(c,t) = weighted_masked_mse(previous_state(c,t), target_state(c,t+1))

    s_c = median_t P(c,t)
    a_c = (1 / s_c) ** beta          (beta = 1.0)
    w_c = a_c / mean_train_winds(a_c)

Only the 10 train trajectories participate. Validation/test winds are excluded.

The heavy loop reads only state_raw, valid_mask, fluid_mask and loss_weight from
HDF5 and reproduces the exact normalization/masking arithmetic used by
DynamicCFDOneStepDataset. A few samples are cross-checked against the dataset
before the frozen JSON is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
    validate_trajectory_hdf5,
)
from dynamic_cfd.training import weighted_masked_mse

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer-path", type=Path, required=True)
    parser.add_argument("--points", type=int, default=250000)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--u-ref", type=float, default=8.0)
    parser.add_argument("--l-ref", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-transitions-per-wind", type=int, default=199,
        help="Fail loudly if a train wind does not have this many accepted transitions.",
    )
    return parser.parse_args()


def persistence_mse_numpy(
    normalizer: DynamicStateNormalizer,
    raw_previous: np.ndarray,
    raw_target: np.ndarray,
    valid_previous: np.ndarray,
    fluid_previous: np.ndarray,
    valid_target: np.ndarray,
    fluid_target: np.ndarray,
    base_weight: np.ndarray,
) -> float:
    """Match DynamicCFDOneStepDataset + weighted_masked_mse exactly, in numpy."""
    previous_mask = valid_previous & fluid_previous
    loss_mask = valid_target & fluid_target
    previous_state = np.zeros((base_weight.size, normalizer.state_dim), dtype=np.float32)
    target_state = np.zeros_like(previous_state)
    if np.any(previous_mask):
        previous_state[previous_mask] = normalizer.encode(raw_previous[previous_mask])
    if np.any(loss_mask):
        target_state[loss_mask] = normalizer.encode(raw_target[loss_mask])
    weight = np.where(loss_mask, base_weight, 0.0).astype(np.float32)
    denominator = float(weight.sum())
    if denominator <= 0:
        raise ValueError("transition has no positive supervised weight")
    point_mse = np.mean(np.square(previous_state - target_state), axis=-1)
    return float(np.sum(point_mse * weight) / denominator)


def main() -> None:
    args = parse_args()
    if args.points <= 0 or args.subset_seed < 0:
        raise ValueError("points must be positive and subset-seed non-negative")
    if args.u_ref <= 0 or args.l_ref <= 0:
        raise ValueError("u-ref and l-ref must be positive")

    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=False,
    )
    normalizer = DynamicStateNormalizer.from_dict(
        json.loads(args.normalizer_path.read_text(encoding="utf-8"))
    )
    if not (normalizer.state_dim in (4, 6)):
        raise ValueError(f"unexpected normalizer state_dim {normalizer.state_dim}")
    if not (normalizer.u_ref_m_per_s == args.u_ref and normalizer.l_ref_m == args.l_ref):
        raise ValueError("normalizer u_ref/l_ref does not match --u-ref/--l-ref")

    train_records = manifest.records_for_split("train", require_production_eligible=True)
    wind_conditions: dict[str, dict] = {}
    raw_medians: dict[str, float] = {}
    verification_targets: dict[str, float] = {}
    for record in train_records:
        shape = validate_trajectory_hdf5(record.hdf5_path, validate_values=False)
        if shape.points != args.points:
            raise ValueError(
                f"trajectory {record.trajectory_id} has {shape.points} points, "
                f"expected {args.points}"
            )
        accepted = record.accepted_transition_indices
        if accepted is None:
            raise ValueError(f"train trajectory {record.trajectory_id} has no accepted transitions")
        if len(accepted) != args.expected_transitions_per_wind:
            raise ValueError(
                f"train wind {record.trajectory_id} has {len(accepted)} accepted transitions, "
                f"expected {args.expected_transitions_per_wind}"
            )
        values: list[float] = []
        with h5py.File(record.hdf5_path, "r") as handle:
            base_weight = np.asarray(handle["loss_weight"])
            for transition in accepted:
                valid_previous = np.asarray(handle["valid_mask"][transition]).astype(bool)
                fluid_previous = np.asarray(handle["fluid_mask"][transition]).astype(bool)
                valid_target = np.asarray(handle["valid_mask"][transition + 1]).astype(bool)
                fluid_target = np.asarray(handle["fluid_mask"][transition + 1]).astype(bool)
                raw_previous = np.asarray(handle["state_raw"][transition])
                raw_target = np.asarray(handle["state_raw"][transition + 1])
                values.append(
                    persistence_mse_numpy(
                        normalizer,
                        raw_previous,
                        raw_target,
                        valid_previous,
                        fluid_previous,
                        valid_target,
                        fluid_target,
                        base_weight,
                    )
                )
        scale = statistics.median(values)
        if record.trajectory_id == train_records[0].trajectory_id:
            verification_targets[record.trajectory_id] = values[0]
        if record.trajectory_id == train_records[-1].trajectory_id:
            verification_targets[record.trajectory_id] = values[-1]
        raw_medians[record.trajectory_id] = scale
        wind_conditions[record.trajectory_id] = {
            "trajectory_id": record.trajectory_id,
            "transitions": len(values),
            "persistence_mse_min": float(min(values)),
            "persistence_mse_median": scale,
            "persistence_mse_mean": float(statistics.mean(values)),
            "persistence_mse_max": float(max(values)),
        }
        print(
            json.dumps(
                {
                    "trajectory_id": record.trajectory_id,
                    "transitions": len(values),
                    "persistence_mse_median": scale,
                },
                sort_keys=True,
            ),
            flush=True,
        )

    # Cross-check a first and last accepted transition against the production dataset.
    dataset = DynamicCFDOneStepDataset(
        manifest,
        "train",
        normalizer,
        subset_points=args.points,
        subset_seed=args.subset_seed,
    )
    check_frames = (0, args.expected_transitions_per_wind - 1)
    first_record = train_records[0]
    last_record = train_records[-1]
    checks = [
        (dataset.sample_indices_for_trajectory(first_record.trajectory_id)[0], first_record),
        (dataset.sample_indices_for_trajectory(last_record.trajectory_id)[-1], last_record),
    ]
    for sample_index, record in checks:
        sample = dataset[sample_index]
        expected = float(
            weighted_masked_mse(
                sample["previous_state"].unsqueeze(0),
                sample["target_state"].unsqueeze(0),
                sample["loss_mask"].unsqueeze(0),
                sample["loss_weight"].unsqueeze(0),
            )
        )
        actual = verification_targets[record.trajectory_id]
        if not np.isclose(actual, expected, rtol=1.0e-5, atol=1.0e-8):
            raise AssertionError(
                f"persistence MSE mismatch for {record.trajectory_id}: "
                f"numpy={actual} dataset={expected}"
            )
        print(
            json.dumps(
                {
                    "verification": record.trajectory_id,
                    "sample_index": sample_index,
                    "numpy_persistence_mse": actual,
                    "dataset_persistence_mse": expected,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    dataset.close()

    beta = 1.0
    inverse_scales = {
        trajectory_id: 1.0 / wind_conditions[trajectory_id]["persistence_mse_median"]
        for trajectory_id in raw_medians
    }
    inverse_mean = statistics.mean(inverse_scales.values())
    weights = {
        trajectory_id: inverse_scales[trajectory_id] / inverse_mean
        for trajectory_id in inverse_scales
    }
    for trajectory_id, entry in wind_conditions.items():
        entry["inverse_scale"] = inverse_scales[trajectory_id]
        entry["weight"] = weights[trajectory_id]

    payload = {
        "schema_version": 1,
        "purpose": (
            "H1 16-wind 1500-update wind-normalized-loss ablation: fixed per-wind "
            "median-persistence loss scales, beta=1.0, mean(w)=1 over 10 train winds"
        ),
        "clean_manifest": {
            "path": str(args.manifest.resolve()),
            "sha256": sha256_file(args.manifest),
        },
        "normalizer": {
            "path": str(args.normalizer_path.resolve()),
            "sha256": sha256_file(args.normalizer_path),
        },
        "points": args.points,
        "subset_seed": args.subset_seed,
        "u_ref_m_per_s": args.u_ref,
        "l_ref_m": args.l_ref,
        "beta": beta,
        "weight_mean": float(statistics.mean(weights.values())),
        "weight_min": float(min(weights.values())),
        "weight_max": float(max(weights.values())),
        "train_trajectory_ids": [record.trajectory_id for record in train_records],
        "wind_conditions": wind_conditions,
        "validation_test_not_included": True,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json_atomic(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "train_winds": len(train_records),
                "weight_mean": payload["weight_mean"],
                "weights": {
                    tid: round(entry["weight"], 4)
                    for tid, entry in wind_conditions.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
