"""Create compact, contiguous HDF5 trajectories for high-point training."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.dynamic_cfd import load_trajectory_manifest, nested_point_indices


POINTWISE = {
    "points_world_m", "query_xyz_normalized", "loss_weight", "state_raw", "valid_mask",
    "fluid_mask", "sdf", "nearest_normal", "wall_velocity", "boundary_feat", "static_fx",
}
STATIC_POINTWISE = {"points_world_m", "query_xyz_normalized", "loss_weight"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points", type=int, default=70000)
    parser.add_argument("--seed", type=int, default=20260803)
    return parser.parse_args()


def write_cache(source_path: Path, output_path: Path, point_indices: np.ndarray) -> None:
    temporary = output_path.with_suffix(".partial.h5")
    if temporary.exists():
        temporary.unlink()
    with h5py.File(source_path, "r") as source, h5py.File(temporary, "w") as target:
        for key, value in source.attrs.items():
            target.attrs[key] = value
        target.attrs["materialized_from"] = str(source_path)
        target.attrs["materialized_point_count"] = int(point_indices.size)
        for name, dataset in source.items():
            if name not in POINTWISE:
                target.create_dataset(name, data=dataset[...])
                continue
            if name in STATIC_POINTWISE:
                # HDF5 fancy indexing of 70k discontiguous points is extremely
                # slow on this shared filesystem. Read this compact vector once.
                values = np.asarray(dataset[:])[point_indices]
                target.create_dataset(name, data=values, chunks=True)
                continue
            shape = (dataset.shape[0], point_indices.size, *dataset.shape[2:])
            chunks = (1, min(point_indices.size, 8192), *dataset.shape[2:])
            output = target.create_dataset(name, shape=shape, dtype=dataset.dtype, chunks=chunks)
            for frame in range(dataset.shape[0]):
                # Sequentially read the 250k source frame, then subset in RAM.
                output[frame] = np.asarray(dataset[frame])[point_indices]
    temporary.replace(output_path)


def main() -> None:
    args = parse_args()
    raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source_quality = {
        entry["trajectory_id"]: entry.get("transition_quality")
        for entry in raw_manifest["trajectories"]
    }
    source_manifest = load_trajectory_manifest(
        args.manifest, require_production_eligible=True, require_hashes=True, verify_hashes=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for record in source_manifest.records:
        with h5py.File(record.hdf5_path, "r") as source:
            total_points = int(source["points_world_m"].shape[0])
        indices = np.sort(nested_point_indices(
            total_points, args.points, seed=args.seed, point_bank_id=record.point_bank_id,
        ))
        output_path = args.output_dir / f"{record.trajectory_id}_n{args.points}.h5"
        if output_path.exists():
            with h5py.File(output_path, "r") as cached:
                complete = int(cached["points_world_m"].shape[0]) == args.points
            if not complete:
                output_path.unlink()
        if not output_path.exists():
            print(f"materializing {record.trajectory_id}", flush=True)
            write_cache(record.hdf5_path, output_path, indices)
        entry = {
            "trajectory_id": record.trajectory_id,
            "robot": record.robot,
            "split": record.split,
            "hdf5_path": str(output_path),
            "training_data_eligible": True,
            "point_bank_id": f"{record.point_bank_id}_n{args.points}_seed{args.seed}",
            "sha256": sha256(output_path),
            "source_hdf5_path": str(record.hdf5_path),
            "source_sha256": record.sha256,
        }
        if source_quality[record.trajectory_id] is not None:
            entry["transition_quality"] = source_quality[record.trajectory_id]
        entries.append(entry)
    payload = {
        "schema_version": 1,
        "dataset_metadata": {
            "dataset_id": f"h1_16wind_partial_5traj_cache_n{args.points}",
            "source_manifest": str(args.manifest.resolve()),
            "source_manifest_sha256": sha256(args.manifest),
            "point_count": args.points,
            "subset_seed": args.seed,
            "cache_only": True,
            "split_unit": "complete_trajectory",
        },
        "trajectories": entries,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "trajectories": len(entries)}, indent=2))


if __name__ == "__main__":
    main()
