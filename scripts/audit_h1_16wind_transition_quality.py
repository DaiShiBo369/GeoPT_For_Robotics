#!/usr/bin/env python3
"""Audit dynamic-CFD transitions and trace deterministic training samples."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import RandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
    nested_point_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points", type=int, required=True)
    parser.add_argument("--subset-seed", type=int, required=True)
    parser.add_argument("--train-seed", type=int, required=True)
    parser.add_argument("--steps-per-epoch", type=int, required=True)
    parser.add_argument("--epoch", type=int, action="append", default=[])
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--velocity-limit", type=float)
    parser.add_argument("--pressure-limit", type=float)
    parser.add_argument("--delta-velocity-limit", type=float, default=20.0)
    parser.add_argument("--robust-z-limit", type=float, default=12.0)
    parser.add_argument("--verify-source-cache", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def weighted_mse(previous: np.ndarray, target: np.ndarray, mask: np.ndarray, weight: np.ndarray) -> float:
    active = mask.astype(bool)
    if not np.any(active):
        return float("nan")
    errors = np.mean(np.square(previous[active] - target[active]), axis=1)
    return float(np.sum(errors * weight[active]) / np.sum(weight[active]))


def percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else float("nan")


def robust_high_outliers(
    rows: list[dict[str, object]], metric: str, z_limit: float
) -> tuple[set[tuple[str, int]], dict[str, dict[str, float]]]:
    """Find isolated high transition values relative to each trajectory's MAD."""
    flagged: set[tuple[str, int]] = set()
    statistics: dict[str, dict[str, float]] = {}
    trajectory_ids = sorted({str(row["trajectory_id"]) for row in rows})
    for trajectory_id in trajectory_ids:
        selected = [row for row in rows if row["trajectory_id"] == trajectory_id]
        values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
        finite = np.isfinite(values)
        if not np.any(finite):
            raise ValueError(f"{trajectory_id} has no finite values for {metric}")
        median = float(np.median(values[finite]))
        mad = float(np.median(np.abs(values[finite] - median)))
        scale = max(1.4826 * mad, np.finfo(np.float64).eps)
        statistics[trajectory_id] = {"median": median, "mad": mad, "scale": scale}
        for row, value in zip(selected, values):
            score = float("inf") if not np.isfinite(value) else max(
                0.0, float((value - median) / scale)
            )
            row[f"{metric}_robust_z"] = score
            if score > z_limit:
                flagged.add((trajectory_id, int(row["frame"])))
    return flagged, statistics


def manifest_physical_limits(
    manifest_path: Path,
    velocity_override: float | None,
    pressure_override: float | None,
) -> dict[str, dict[str, float]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    limits: dict[str, dict[str, float]] = {}
    for entry in payload["trajectories"]:
        trajectory_id = str(entry["trajectory_id"])
        sampling = entry.get("endpoint_sampling", {})
        velocity = velocity_override
        pressure = pressure_override
        if velocity is None:
            velocity = sampling.get("speed_limit_m_per_s")
        if pressure is None:
            pressure = sampling.get("abs_pressure_limit_m2_per_s2")
        if velocity is None or pressure is None:
            raise ValueError(
                f"{trajectory_id} needs endpoint_sampling physical limits or explicit overrides"
            )
        if float(velocity) <= 0 or float(pressure) <= 0:
            raise ValueError(f"{trajectory_id} physical limits must be positive")
        limits[trajectory_id] = {
            "velocity_limit_m_per_s": float(velocity),
            "pressure_limit_kinematic": float(pressure),
        }
    return limits


def transition_row(
    trajectory_id: str,
    frame: int,
    previous_raw: np.ndarray,
    target_raw: np.ndarray,
    previous_mask: np.ndarray,
    target_mask: np.ndarray,
    weight: np.ndarray,
    normalizer: DynamicStateNormalizer,
) -> dict[str, object]:
    previous_fluid = previous_mask.astype(bool)
    target_fluid = target_mask.astype(bool)
    active = target_fluid
    persistent = previous_fluid & target_fluid
    previous_encoded = np.zeros_like(previous_raw, dtype=np.float32)
    target_encoded = np.zeros_like(target_raw, dtype=np.float32)
    previous_encoded[previous_fluid] = normalizer.encode(previous_raw[previous_fluid])
    target_encoded[target_fluid] = normalizer.encode(target_raw[target_fluid])
    delta_velocity = target_raw[persistent, :3] - previous_raw[persistent, :3]
    previous_velocity = previous_raw[previous_fluid, :3]
    previous_pressure = previous_raw[previous_fluid, 3]
    velocity = target_raw[active, :3]
    pressure = target_raw[active, 3]
    return {
        "trajectory_id": trajectory_id,
        "frame": frame,
        "next_frame": frame + 1,
        "active_points": int(active.sum()),
        "active_fraction": float(active.mean()),
        "mask_flips": int(np.count_nonzero(previous_fluid != target_fluid)),
        "target_fluid_finite": bool(np.isfinite(target_raw[target_fluid]).all()),
        "previous_fluid_finite": bool(np.isfinite(previous_raw[previous_fluid]).all()),
        "persistent_fluid_finite": bool(
            np.isfinite(previous_raw[persistent]).all() and np.isfinite(target_raw[persistent]).all()
        ),
        "previous_velocity_abs_max_m_per_s": float(np.max(np.abs(previous_velocity))),
        "previous_pressure_abs_max_kinematic": float(np.max(np.abs(previous_pressure))),
        "velocity_abs_max_m_per_s": float(np.max(np.abs(velocity))),
        "velocity_norm_p99_m_per_s": percentile(np.linalg.norm(velocity, axis=1), 99.0),
        "pressure_abs_max_kinematic": float(np.max(np.abs(pressure))),
        "pressure_abs_p99_kinematic": percentile(np.abs(pressure), 99.0),
        "delta_velocity_norm_mean_m_per_s": float(np.mean(np.linalg.norm(delta_velocity, axis=1))) if delta_velocity.size else 0.0,
        "delta_velocity_norm_p99_m_per_s": percentile(np.linalg.norm(delta_velocity, axis=1), 99.0),
        "delta_velocity_norm_max_m_per_s": float(np.max(np.linalg.norm(delta_velocity, axis=1))) if delta_velocity.size else 0.0,
        "persistence_mse_normalized": weighted_mse(
            previous_encoded, target_encoded, active, weight
        ),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_progress(path: Path, completed: list[str], total: int) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "completed_trajectories": completed,
        "trajectory_count": total,
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def trace_epoch_samples(dataset: DynamicCFDOneStepDataset, seed: int, epoch: int, count: int) -> list[dict[str, object]]:
    sampler = RandomSampler(
        dataset,
        replacement=True,
        num_samples=count,
        generator=torch.Generator().manual_seed(seed * 1_000_003 + epoch),
    )
    rows = []
    for position, index in enumerate(sampler):
        record_index, frame = dataset._samples[index]
        rows.append({
            "epoch": epoch,
            "draw": position,
            "dataset_index": int(index),
            "trajectory_id": dataset.records[record_index].trajectory_id,
            "frame": frame,
            "next_frame": frame + 1,
        })
    return rows


def source_cache_check(record, cache_path: Path, points: int, subset_seed: int, frame: int) -> dict[str, object]:
    with h5py.File(cache_path, "r") as cache:
        source_path = Path(cache.attrs["materialized_from"])
        with h5py.File(source_path, "r") as source:
            source_count = int(source["points_world_m"].shape[0])
            indices = np.sort(nested_point_indices(
                source_count, points, seed=subset_seed,
                point_bank_id=str(cache.attrs["point_bank_id"]),
            ))
            checks = {}
            for key in ("state_raw", "valid_mask", "fluid_mask", "static_fx", "boundary_feat"):
                cache_value = np.asarray(cache[key][frame])
                source_value = np.asarray(source[key][frame, indices])
                checks[key] = {
                    "equal": bool(np.array_equal(cache_value, source_value)),
                    "max_abs_difference": float(np.max(np.abs(cache_value.astype(np.float64) - source_value.astype(np.float64)))),
                }
    return {
        "trajectory_id": record.trajectory_id,
        "frame": frame,
        "source_hdf5": str(source_path),
        "checks": checks,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_trajectory_manifest(args.manifest, require_production_eligible=True)
    physical_limits = manifest_physical_limits(
        args.manifest, args.velocity_limit, args.pressure_limit
    )
    normalizer = DynamicStateNormalizer.from_dict(json.loads(args.normalizer.read_text()))
    rows: list[dict[str, object]] = []
    records_by_id = {record.trajectory_id: record for record in manifest.records}
    completed_trajectories: list[str] = []
    for record in manifest.records:
        print(f"auditing {record.trajectory_id}", flush=True)
        with h5py.File(record.hdf5_path, "r") as handle:
            weight = np.asarray(handle["loss_weight"])
            for frame in range(handle["state_raw"].shape[0] - 1):
                previous = np.asarray(handle["state_raw"][frame])
                target = np.asarray(handle["state_raw"][frame + 1])
                previous_mask = np.asarray(handle["valid_mask"][frame]) & np.asarray(handle["fluid_mask"][frame])
                target_mask = np.asarray(handle["valid_mask"][frame + 1]) & np.asarray(handle["fluid_mask"][frame + 1])
                rows.append(transition_row(
                    record.trajectory_id, frame, previous, target, previous_mask, target_mask,
                    weight, normalizer,
                ))
        completed_trajectories.append(record.trajectory_id)
        write_progress(args.output_dir / "progress.json", completed_trajectories, len(manifest.records))
    robust_metrics = (
        "delta_velocity_norm_p99_m_per_s",
        "delta_velocity_norm_max_m_per_s",
        "persistence_mse_normalized",
    )
    robust_flags: dict[str, set[tuple[str, int]]] = {}
    robust_statistics: dict[str, dict[str, dict[str, float]]] = {}
    for metric in robust_metrics:
        robust_flags[metric], robust_statistics[metric] = robust_high_outliers(
            rows, metric, args.robust_z_limit
        )

    for row in rows:
        reasons = []
        limits = physical_limits[str(row["trajectory_id"])]
        row.update(limits)
        if not row["target_fluid_finite"] or not row["previous_fluid_finite"]:
            reasons.append("nonfinite_fluid_state")
        if max(
            float(row["previous_velocity_abs_max_m_per_s"]),
            float(row["velocity_abs_max_m_per_s"]),
        ) > limits["velocity_limit_m_per_s"]:
            reasons.append("velocity_limit")
        if max(
            float(row["previous_pressure_abs_max_kinematic"]),
            float(row["pressure_abs_max_kinematic"]),
        ) > limits["pressure_limit_kinematic"]:
            reasons.append("pressure_limit")
        if float(row["delta_velocity_norm_max_m_per_s"]) > args.delta_velocity_limit:
            reasons.append("delta_velocity_limit")
        key = (str(row["trajectory_id"]), int(row["frame"]))
        for metric in robust_metrics:
            if key in robust_flags[metric]:
                reasons.append(f"robust_outlier:{metric}")
        row["accepted"] = not reasons
        row["rejection_reasons"] = ";".join(reasons)
    rows.sort(key=lambda row: float(row["persistence_mse_normalized"]), reverse=True)
    write_csv(args.output_dir / "all_transition_quality.csv", rows)
    top = rows[:args.top_k]
    write_csv(args.output_dir / "highest_persistence_transitions.csv", top)

    dataset = DynamicCFDOneStepDataset(
        manifest, "train", normalizer, subset_points=args.points, subset_seed=args.subset_seed
    )
    traces = [
        sample for epoch in args.epoch
        for sample in trace_epoch_samples(dataset, args.train_seed, epoch, args.steps_per_epoch)
    ]
    quality = {(row["trajectory_id"], row["frame"]): row for row in rows}
    for sample in traces:
        sample.update(quality[(sample["trajectory_id"], sample["frame"])])
    if traces:
        write_csv(args.output_dir / "traced_training_epochs.csv", traces)

    flagged = {(row["trajectory_id"], int(row["frame"])) for row in top}
    flagged.update((row["trajectory_id"], int(row["frame"])) for row in traces)
    source_checks = []
    if args.verify_source_cache:
        source_checks = [
            source_cache_check(records_by_id[trajectory_id], records_by_id[trajectory_id].hdf5_path,
                               args.points, args.subset_seed, frame)
            for trajectory_id, frame in sorted(flagged)
        ]
    (args.output_dir / "source_cache_checks.json").write_text(
        json.dumps(source_checks, indent=2) + "\n", encoding="utf-8"
    )
    dataset.close()
    accepted_by_trajectory: dict[str, list[int]] = {}
    rejected_by_trajectory: dict[str, list[int]] = {}
    for row in rows:
        target = accepted_by_trajectory if row["accepted"] else rejected_by_trajectory
        target.setdefault(str(row["trajectory_id"]), []).append(int(row["frame"]))
    audit_path = args.output_dir / "all_transition_quality.csv"
    report = {
        "transition_count": len(rows),
        "top_persistence_mse": top[0]["persistence_mse_normalized"],
        "traced_epochs": args.epoch,
        "source_cache_checks": len(source_checks),
        "all_source_cache_checks_equal": all(
            check["equal"] for item in source_checks for check in item["checks"].values()
        ),
        "thresholds": {
            "delta_velocity_limit_m_per_s": args.delta_velocity_limit,
            "robust_z_limit": args.robust_z_limit,
        },
        "trajectory_physical_limits": physical_limits,
        "robust_statistics": robust_statistics,
        "audit_csv_sha256": sha256(audit_path),
        "accepted_transition_indices": accepted_by_trajectory,
        "rejected_transition_indices": rejected_by_trajectory,
    }
    (args.output_dir / "audit_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
