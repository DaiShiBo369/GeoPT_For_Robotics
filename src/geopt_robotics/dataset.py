from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .config import resolve_run_path
from .winds import Wind, configured_winds


def normalize_geometry(points: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    extent_x = float(bounds[1, 0] - bounds[0, 0])
    if extent_x <= 0:
        raise ValueError("Geometry x extent must be positive")
    scale = 5.0 / extent_x
    center = 0.5 * (bounds[0] + bounds[1])
    normalized = (np.asarray(points, dtype=np.float32) - center) * scale
    return normalized.astype(np.float32), scale, center.astype(np.float32)


def volume_features(points: np.ndarray, bounds: np.ndarray, distance: np.ndarray,
                    nearest_normals: np.ndarray, wind: Wind) -> np.ndarray:
    position, scale, _ = normalize_geometry(points, bounds)
    direction = np.asarray(wind.vector, dtype=np.float32) / max(wind.speed, 1e-12)
    dynamics = np.tile(np.r_[direction, wind.speed / 8.0], (len(points), 1))
    return np.c_[position, distance * scale, nearest_normals, dynamics].astype(np.float32)


def surface_features(points: np.ndarray, bounds: np.ndarray, normals: np.ndarray, wind: Wind) -> np.ndarray:
    position, _, _ = normalize_geometry(points, bounds)
    marker = np.ones((len(points), 1), dtype=np.float32)
    direction = np.asarray(wind.vector, dtype=np.float32) / max(wind.speed, 1e-12)
    dynamics = np.tile(np.r_[direction, wind.speed / 8.0], (len(points), 1))
    return np.c_[position, marker, normals, dynamics].astype(np.float32)


def _block_by_name(dataset, name: str):
    if getattr(dataset, "name", None) == name:
        return dataset
    if hasattr(dataset, "keys"):
        for key in dataset.keys():
            block = dataset[key]
            if key == name or str(key).endswith(f"/{name}"):
                return block
            nested = _block_by_name(block, name) if block is not None else None
            if nested is not None:
                return nested
    return None


def _array(dataset, name: str) -> np.ndarray:
    if name in dataset.cell_data:
        return np.asarray(dataset.cell_data[name])
    if name in dataset.point_data:
        return np.asarray(dataset.point_data[name])
    candidates = list(dataset.cell_data.keys()) + list(dataset.point_data.keys())
    raise KeyError(f"Field {name!r} not found; available={candidates}")


def _openfoam_read(case: Path):
    import pyvista as pv

    marker = case / f"{case.name}.foam"
    marker.touch(exist_ok=True)
    reader = pv.OpenFOAMReader(marker)
    reader.set_active_time_value(max(reader.time_values))
    reader.cell_to_point_creation = False
    return reader.read()


def _postprocess_wall_shear(case: Path, config: dict) -> None:
    bashrc = Path(config["openfoam"]["root"]) / "etc/bashrc"
    # The solver must construct the RAS model before wallShearStress can execute.
    command = f"source {bashrc} >/dev/null 2>&1 && simpleFoam -postProcess -func wallShearStress -latestTime -case {case}"
    process = subprocess.run(["bash", "-lc", command], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, check=False)
    if process.returncode:
        raise RuntimeError(f"wallShearStress failed for {case}:\n{process.stdout[-2000:]}")


def _sample_indices(centers: np.ndarray, bounds: np.ndarray, config: dict,
                    rng: np.random.Generator, wind: Wind) -> np.ndarray:
    target = min(int(config["dataset"]["volume_points"]), len(centers))
    margin = float(config["dataset"]["body_box_margin_m"])
    wake_length = float(config["dataset"]["wake_length_m"])
    body_min, body_max = bounds[0] - margin, bounds[1] + margin
    near = np.all((centers >= body_min) & (centers <= body_max), axis=1)
    direction = np.asarray(wind.vector, dtype=np.float32) / max(wind.speed, 1e-12)
    body_center = 0.5 * (bounds[0] + bounds[1])
    relative = centers - body_center
    downstream = relative @ direction
    corners = np.asarray(np.meshgrid(*zip(bounds[0], bounds[1]))).T.reshape(-1, 3)
    body_end = float(np.max((corners - body_center) @ direction))
    transverse = relative - downstream[:, None] * direction
    transverse_limit = 0.5 * float(np.linalg.norm(bounds[1] - bounds[0])) + margin
    wake = ((downstream > body_end) & (downstream < body_end + wake_length)
            & (np.linalg.norm(transverse, axis=1) < transverse_limit))
    pools = [np.flatnonzero(near), np.flatnonzero(wake & ~near), np.flatnonzero(~near & ~wake)]
    quotas = [int(target * 0.5), int(target * 0.3)]
    quotas.append(target - sum(quotas))
    selected = []
    for pool, quota in zip(pools, quotas):
        count = min(quota, len(pool))
        if count:
            selected.append(rng.choice(pool, count, replace=False))
    result = np.unique(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)
    if len(result) < target:
        remaining = np.setdiff1d(np.arange(len(centers)), result, assume_unique=False)
        result = np.r_[result, rng.choice(remaining, min(target - len(result), len(remaining)), replace=False)]
    rng.shuffle(result)
    return result[:target]


def _surface_mesh(config: dict):
    import trimesh

    path = resolve_run_path(config, config["geometry"]["production_surface"])
    return trimesh.load_mesh(path, force="mesh", process=False)


def export_case_dataset(config: dict, wind: Wind) -> dict:
    case = Path(config["run_root"]) / "cases" / wind.case_id
    convergence = json.loads((case / "convergence.json").read_text(encoding="utf-8"))
    if not convergence.get("accepted"):
        raise RuntimeError(f"Refusing to export unconverged case {wind.case_id}")
    if config.get("steady_hifi"):
        quality_path = case / "cfd_quality.json"
        quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
        if not quality.get("accepted"):
            raise RuntimeError(f"Refusing to export CFD case without high-fidelity acceptance: {wind.case_id}")
    _postprocess_wall_shear(case, config)
    multiblock = _openfoam_read(case)
    internal = _block_by_name(multiblock, "internalMesh")
    robot = _block_by_name(multiblock, "robot")
    if internal is None or robot is None:
        raise RuntimeError(f"Could not find internalMesh/robot blocks in {case}")

    surface = _surface_mesh(config)
    bounds = np.asarray(surface.bounds, dtype=np.float32)
    surface_vertices = np.asarray(surface.vertices, dtype=np.float32)
    surface_vertex_normals = np.asarray(surface.vertex_normals, dtype=np.float32)
    nearest_tree = cKDTree(surface_vertices)
    rng = np.random.default_rng(int(config["dataset"]["seed"]))

    centers = np.asarray(internal.cell_centers().points, dtype=np.float32)
    volume_idx = _sample_indices(centers, bounds, config, rng, wind)
    volume_points = centers[volume_idx]
    distance, nearest_idx = nearest_tree.query(volume_points, workers=-1)
    volume_x = volume_features(volume_points, bounds, distance.astype(np.float32),
                               surface_vertex_normals[nearest_idx], wind)
    volume_u = _array(internal, "U")[volume_idx].astype(np.float32)
    volume_p = (_array(internal, "p")[volume_idx, None] * float(config["openfoam"]["density_kg_m3"])).astype(np.float32)
    volume_y = np.c_[volume_u, volume_p].astype(np.float32)

    robot_with_sizes = robot.compute_cell_sizes(length=False, area=True, volume=False)
    robot_points = np.asarray(robot.cell_centers().points, dtype=np.float32)
    robot_areas_all = np.asarray(robot_with_sizes.cell_data["Area"], dtype=np.float32)
    surface_limit = min(int(config["dataset"]["surface_points"]), len(robot_points))
    surface_idx = rng.choice(len(robot_points), surface_limit, replace=False)
    robot_points = robot_points[surface_idx]
    robot_areas = robot_areas_all[surface_idx]
    _, nearest_surface = nearest_tree.query(robot_points, workers=-1)
    robot_normals = surface_vertex_normals[nearest_surface]
    surface_x = surface_features(robot_points, bounds, robot_normals, wind)
    surface_p = (_array(robot, "p")[surface_idx, None] * float(config["openfoam"]["density_kg_m3"])).astype(np.float32)
    shear = _array(robot, "wallShearStress")[surface_idx]
    shear = (shear * float(config["openfoam"]["density_kg_m3"])).astype(np.float32)
    surface_y = np.c_[surface_p, shear].astype(np.float32)

    output = Path(config["run_root"]) / "dataset" / f"{wind.case_id}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, volume_x=volume_x, volume_y=volume_y, volume_points=volume_points,
                        surface_x=surface_x, surface_y=surface_y,
                        surface_points=robot_points, surface_normals=robot_normals,
                        surface_areas=robot_areas,
                        surface_sampling_weight=np.float32(len(robot_areas_all) / surface_limit))
    return {"case_id": wind.case_id, "split": wind.split, "path": str(output),
            "volume_points": len(volume_x), "surface_points": len(surface_x)}


def export_dataset(config: dict, case_id: str | None = None) -> dict:
    winds = [wind for wind in configured_winds(config) if case_id is None or wind.case_id == case_id]
    if not winds:
        raise ValueError(f"Unknown case id: {case_id}")
    manifest_path = Path(config["run_root"]) / "dataset/manifest.json"
    existing = {row["case_id"]: row for row in json.loads(manifest_path.read_text())["cases"]} \
        if manifest_path.exists() else {}
    for wind in winds:
        existing[wind.case_id] = export_case_dataset(config, wind)
    manifest = {"cases": [existing[key] for key in sorted(existing)],
                "feature_width": 11, "target_width": 4,
                "pressure_units": "Pa", "velocity_units": "m/s", "shear_units": "Pa"}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
