from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .dataset import _array, _block_by_name, _openfoam_read, _sample_indices, volume_features
from .config import sha256
from .winds import Wind


ROBOTS = ("Unitree_H1_h1", "Unitree_G1_g1_29dof")


def pose_split(config: dict, phase: int) -> str:
    for split in ("train", "validation", "test"):
        if phase in config["pose_dataset"][f"{split}_phases"]:
            return split
    raise ValueError(f"Phase {phase} is absent from the pose split")


def validate_pose_inventory(config: dict, inventory: dict, require_complete: bool = True) -> None:
    rows = inventory["rows"]
    expected = {(robot, phase) for robot in ROBOTS for phase in range(10)}
    actual = [(row["robot"], int(row["phase"])) for row in rows]
    if len(actual) != 20 or set(actual) != expected or len(actual) != len(set(actual)):
        raise RuntimeError("Pose inventory must contain each of the 20 (robot, phase) keys exactly once")
    hashes = [row["cfd_surface_sha256"] for row in rows]
    if len(set(hashes)) != 20:
        raise RuntimeError("Pose inventory contains duplicate CFD surfaces")
    split_counts = {split: 0 for split in ("train", "validation", "test")}
    per_robot = {robot: {split: 0 for split in split_counts} for robot in ROBOTS}
    for row in rows:
        split = pose_split(config, int(row["phase"]))
        split_counts[split] += 1
        per_robot[row["robot"]][split] += 1
        if require_complete and not (row["mesh_ready"] and row["converged"]):
            raise RuntimeError(f"Pose is not training-ready: {row['case_id']}")
    if split_counts != {"train": 14, "validation": 2, "test": 4}:
        raise RuntimeError(f"Expected a 14/2/4 pose split, found {split_counts}")
    if any(counts != {"train": 7, "validation": 1, "test": 2}
           for counts in per_robot.values()):
        raise RuntimeError(f"Each robot must have a 7/1/2 split, found {per_robot}")


def _case_seed(base_seed: int, case_id: str) -> int:
    digest = hashlib.sha256(case_id.encode("ascii")).digest()
    return base_seed + int.from_bytes(digest[:4], "little")


def export_pose_case(config: dict, row: dict) -> dict:
    case = Path(row["case_path"])
    surface_path = Path(row["cfd_surface_path"])
    import trimesh

    surface = trimesh.load_mesh(surface_path, force="mesh", process=False)
    bounds = np.asarray(surface.bounds, dtype=np.float32)
    surface_vertices = np.asarray(surface.vertices, dtype=np.float32)
    surface_normals = np.asarray(surface.vertex_normals, dtype=np.float32)
    nearest_tree = cKDTree(surface_vertices)

    multiblock = _openfoam_read(case)
    internal = _block_by_name(multiblock, "internalMesh")
    if internal is None:
        raise RuntimeError(f"Could not find internalMesh in {case}")
    centers = np.asarray(internal.cell_centers().points, dtype=np.float32)
    wind = Wind(pose_split(config, int(row["phase"])), 5.0, 0.0)
    rng = np.random.default_rng(_case_seed(int(config["dataset"]["seed"]), row["case_id"]))
    selected = _sample_indices(centers, bounds, config, rng, wind)
    points = centers[selected]
    distance, nearest = nearest_tree.query(
        points, workers=int(config["dataset"].get("query_workers", 1))
    )
    features = volume_features(
        points, bounds, distance.astype(np.float32), surface_normals[nearest], wind
    )
    velocity = _array(internal, "U")[selected].astype(np.float32)
    pressure = (
        _array(internal, "p")[selected, None] * float(config["openfoam"]["density_kg_m3"])
    ).astype(np.float32)
    target = np.c_[velocity, pressure].astype(np.float32)

    output = Path(config["run_root"]) / "dataset" / f"{row['case_id']}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        volume_x=features,
        volume_y=target,
        volume_points=points,
        robot=np.asarray(row["robot"]),
        phase=np.int32(row["phase"]),
        geometry_sha256=np.asarray(row["cfd_surface_sha256"]),
    )
    return {
        "case_id": row["case_id"],
        "robot": row["robot"],
        "phase": int(row["phase"]),
        "split": wind.split,
        "path": str(output),
        "dataset_sha256": sha256(output),
        "source_case": str(case),
        "geometry_sha256": row["cfd_surface_sha256"],
        "flow_direction_m_s": [-5.0, 0.0, 0.0],
        "volume_points": len(points),
    }


def export_pose_dataset(config: dict, case_id: str | None = None) -> dict:
    inventory_path = Path(config["pose_dataset"]["inventory"])
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    validate_pose_inventory(config, inventory, require_complete=case_id is None)
    selected = [row for row in inventory["rows"] if case_id is None or row["case_id"] == case_id]
    if not selected:
        raise ValueError(f"Unknown pose case: {case_id}")
    if any(not (row["mesh_ready"] and row["converged"]) for row in selected):
        raise RuntimeError("Refusing to export an incomplete or unconverged pose")

    manifest_path = Path(config["run_root"]) / "dataset/manifest.json"
    existing = {
        row["case_id"]: row
        for row in json.loads(manifest_path.read_text(encoding="utf-8"))["cases"]
    } if manifest_path.exists() else {}
    for row in selected:
        prior = existing.get(row["case_id"])
        prior_path = Path(prior["path"]) if prior and prior.get("path") else None
        reusable = bool(
            prior_path and prior_path.is_file()
            and prior.get("geometry_sha256") == row["cfd_surface_sha256"]
            and prior.get("volume_points") == int(config["dataset"]["volume_points"])
            and prior.get("dataset_sha256") == sha256(prior_path)
        )
        existing[row["case_id"]] = prior if reusable else export_pose_case(config, row)
    cases = [existing[key] for key in sorted(existing)]
    manifest = {
        "experiment": "H1/G1 20-pose cross-pose generalization",
        "source_inventory": str(inventory_path),
        "cases": cases,
        "split_counts": {
            split: sum(row["split"] == split for row in cases)
            for split in ("train", "validation", "test")
        },
        "feature_width": 11,
        "target_width": 4,
        "targets": ["Ux", "Uy", "Uz", "p_Pa"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
