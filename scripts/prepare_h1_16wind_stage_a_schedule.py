#!/usr/bin/env python3
"""Freeze the Stage A no-replacement window schedule and fixed train probe."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
)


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
    parser.add_argument("--window-size", type=int, default=25)
    parser.add_argument("--total-updates", type=int, default=3000)
    parser.add_argument("--schedule-seed", type=int, default=20260816)
    parser.add_argument("--probe-frames", type=int, nargs="+", default=(49, 149))
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.window_size <= 0 or args.total_updates <= 0:
        raise ValueError("window-size and total-updates must be positive")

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
    train_records = manifest.records_for_split("train", require_production_eligible=True)
    if len(train_records) != 10:
        raise ValueError(f"expected 10 train trajectories, got {len(train_records)}")

    windows_by_trajectory: dict[str, list[dict]] = {}
    probe_entries: list[dict] = []
    expected_transitions = 199
    for record in train_records:
        sample_indices = dataset.sample_indices_for_trajectory(record.trajectory_id)
        if len(sample_indices) != expected_transitions:
            raise ValueError(
                f"train wind {record.trajectory_id} has {len(sample_indices)} transitions, "
                f"expected {expected_transitions}"
            )
        windows = []
        for start in range(0, expected_transitions, args.window_size):
            stop = min(start + args.window_size, expected_transitions)
            window_sample_indices = sample_indices[start:stop]
            window_id = f"{record.trajectory_id}_w{len(windows):02d}"
            windows.append(
                {
                    "window_id": window_id,
                    "trajectory_id": record.trajectory_id,
                    "transition_count": len(window_sample_indices),
                    "input_frame_start": start,
                    "input_frame_end": stop - 1,
                    "sample_indices": list(window_sample_indices),
                }
            )
        if sum(window["transition_count"] for window in windows) != expected_transitions:
            raise ValueError(f"window split does not cover all transitions for {record.trajectory_id}")
        windows_by_trajectory[record.trajectory_id] = windows
        for frame in args.probe_frames:
            if frame < 0 or frame >= expected_transitions:
                raise ValueError(f"probe frame {frame} out of range for {record.trajectory_id}")
            window = next(
                window
                for window in windows
                if window["input_frame_start"] <= frame <= window["input_frame_end"]
            )
            probe_entries.append(
                {
                    "probe_id": f"{record.trajectory_id}_t{frame}",
                    "trajectory_id": record.trajectory_id,
                    "input_frame_index": frame,
                    "target_frame_index": frame + 1,
                    "window_id": window["window_id"],
                    "sample_index": int(sample_indices[frame]),
                }
            )
    dataset.close()

    windows_per_trajectory = len(next(iter(windows_by_trajectory.values())))
    if any(len(windows) != windows_per_trajectory for windows in windows_by_trajectory.values()):
        raise ValueError("train trajectories have inconsistent window counts")

    passes = []
    flat_schedule: list[dict] = []
    pass_index = 1
    while len(flat_schedule) < args.total_updates:
        rng = np.random.default_rng(args.schedule_seed * 1_000_003 + pass_index)
        pools = {trajectory_id: list(windows) for trajectory_id, windows in windows_by_trajectory.items()}
        rounds = []
        while any(pools.values()):
            current_round = []
            for trajectory_id in train_records:
                pool = pools[trajectory_id.trajectory_id if hasattr(trajectory_id, "trajectory_id") else trajectory_id]
                if pool:
                    position = int(rng.integers(0, len(pool)))
                    current_round.append(pool.pop(position))
            rng.shuffle(current_round)
            rounds.append(current_round)
            for window in current_round:
                for step_index, sample_index in enumerate(window["sample_indices"], start=1):
                    flat_schedule.append(
                        {
                            "optimizer_update": len(flat_schedule) + 1,
                            "data_pass": pass_index,
                            "round": len(rounds),
                            "window_id": window["window_id"],
                            "window_step": step_index,
                            "sample_index": int(sample_index),
                        }
                    )
        passes.append(
            {
                "data_pass": pass_index,
                "rounds": [[window["window_id"] for window in current_round] for current_round in rounds],
            }
        )
        pass_index += 1

    flat_schedule = flat_schedule[: args.total_updates]
    for index, entry in enumerate(flat_schedule):
        entry["optimizer_update"] = index + 1

    first_pass_updates = sum(
        1 for entry in flat_schedule if entry["data_pass"] == 1
    )
    first_pass_samples = {
        entry["sample_index"] for entry in flat_schedule if entry["data_pass"] == 1
    }
    expected_samples = set(range(expected_transitions * len(train_records)))
    coverage_complete = first_pass_samples == expected_samples
    if first_pass_updates != expected_transitions * len(train_records) or not coverage_complete:
        raise RuntimeError("first data pass does not cover every training transition exactly once")

    window_manifest = {
        "schema_version": 1,
        "purpose": "H1 16-wind multistage protocol Stage A no-replacement window schedule",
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
        "window_size": args.window_size,
        "schedule_seed": args.schedule_seed,
        "total_updates": args.total_updates,
        "train_trajectories": [record.trajectory_id for record in train_records],
        "windows_per_trajectory": windows_per_trajectory,
        "total_windows": sum(len(windows) for windows in windows_by_trajectory.values()),
        "windows": {
            trajectory_id: windows for trajectory_id, windows in windows_by_trajectory.items()
        },
        "passes": passes,
        "flat_schedule": flat_schedule,
        "first_pass_transitions": first_pass_updates,
        "first_pass_coverage_complete": coverage_complete,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    probe_manifest = {
        "schema_version": 1,
        "purpose": "Fixed train probe for the H1 16-wind multistage protocol",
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
        "probe_frames": list(args.probe_frames),
        "probe_count": len(probe_entries),
        "probes": probe_entries,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    window_path = args.output_dir / "stage_a_window_manifest.json"
    probe_path = args.output_dir / "stage_a_train_probe_manifest.json"
    write_json_atomic(window_path, window_manifest)
    write_json_atomic(probe_path, probe_manifest)
    print(
        json.dumps(
            {
                "window_manifest": str(window_path),
                "probe_manifest": str(probe_path),
                "windows": window_manifest["total_windows"],
                "first_pass_transitions": first_pass_updates,
                "first_pass_coverage_complete": coverage_complete,
                "total_updates": args.total_updates,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
