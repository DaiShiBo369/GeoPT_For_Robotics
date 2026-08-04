from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import validate_trajectory_hdf5
from dynamic_cfd.diagnostic_overfit import (
    finite_difference_link_velocity,
    select_nested_stratified_point_indices,
    select_stratified_point_indices,
)


DEFAULT_SOURCE = Path(
    "/essfs10/houyujie/data/robot_urdf_subset/postprocess_hyj/"
    "dynamic_openfoam_h1_walking"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the H1 legacy CFD chain for diagnostic one-batch overfitting"
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ms", type=int, default=5)
    parser.add_argument("--end-ms", type=int, default=50)
    parser.add_argument("--stride-ms", type=int, default=5)
    parser.add_argument("--points", type=int, default=8192)
    parser.add_argument("--nested-subset-points", type=int)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--l-ref", type=float, default=1.0)
    parser.add_argument("--speed-normalization", type=float, default=8.0)
    parser.add_argument("--max-export-speed", type=float)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def interval_dir(root: Path, current_ms: int, next_ms: int) -> Path:
    if (current_ms, next_ms) == (575, 580):
        path = root / "posewise_interval_legacy_offset_bridge_t000575ms_to_t000580ms_v1"
    else:
        path = root / f"posewise_interval_t{current_ms:06d}ms_to_t{next_ms:06d}ms_v1"
    if not path.is_dir():
        raise FileNotFoundError(f"missing legacy interval: {path}")
    return path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def frame_sources(root: Path, frame_ms: list[int]) -> tuple[list[dict], list[Path]]:
    intervals = [
        interval_dir(root, current, next_value)
        for current, next_value in zip(frame_ms[:-1], frame_ms[1:])
    ]
    first_plan = load_json(intervals[0] / "interval_plan.json")
    first_directory = Path(first_plan["source_state"]["directory"])
    sources = [
        {
            "time_ms": frame_ms[0],
            "case": first_directory.parent,
            "time_name": first_directory.name,
            "U": first_directory / "U",
            "p": first_directory / "p",
        }
    ]
    for time_ms, path in zip(frame_ms[1:], intervals):
        summary = load_json(path / "interval_summary.json")
        if not summary.get("numerical_chain_acceptance", {}).get("passed", False):
            raise ValueError(f"legacy interval did not pass its numerical gate: {path}")
        final_u = Path(summary["output_artifacts_sha256"]["final_U"]["path"])
        final_p = Path(summary["output_artifacts_sha256"]["final_p"]["path"])
        sources.append(
            {
                "time_ms": time_ms,
                "case": final_u.parent.parent,
                "time_name": final_u.parent.name,
                "U": final_u,
                "p": final_p,
            }
        )
    for source in sources:
        for key in ("U", "p"):
            if not source[key].is_file():
                raise FileNotFoundError(f"missing endpoint field: {source[key]}")
    return sources, intervals


def read_openfoam_frame(source: dict):
    import pyvista as pv

    case = Path(source["case"])
    with tempfile.TemporaryDirectory(prefix="geopt_h1_legacy_") as temporary:
        mirror = Path(temporary)
        for name in ("constant", "system", source["time_name"]):
            os.symlink(case / name, mirror / name, target_is_directory=True)
        marker = mirror / "case.foam"
        marker.touch()
        reader = pv.OpenFOAMReader(marker)
        reader.set_active_time_value(float(source["time_name"]))
        mesh = reader.read()
        internal = mesh["internalMesh"]
        boundary = mesh["boundary"]
        if "robot" not in boundary.keys() or "inlet" not in boundary.keys():
            raise ValueError(f"OpenFOAM case lacks robot/inlet patches: {case}")
        return internal.copy(deep=True), boundary["robot"].copy(deep=True), boundary[
            "inlet"
        ].copy(deep=True)


def robot_features(points: np.ndarray, robot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyvista as pv
    from scipy.spatial import cKDTree

    surface = robot.triangulate().compute_normals(
        cell_normals=True,
        point_normals=False,
        consistent_normals=True,
        auto_orient_normals=True,
        inplace=False,
    )
    centres = np.asarray(surface.cell_centers().points)
    normals = np.asarray(surface.cell_data["Normals"])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, np.finfo(np.float64).tiny)
    distance, nearest = cKDTree(centres).query(points, workers=-1)
    selected = pv.PolyData(points).select_enclosed_points(
        surface, tolerance=0.0, check_surface=False
    )
    inside = np.asarray(selected.point_data["SelectedPoints"]).astype(bool)
    sdf = np.where(inside, -distance, distance)
    return sdf, normals[nearest], ~inside


def sample_state(points: np.ndarray, internal) -> tuple[np.ndarray, np.ndarray]:
    if "U" not in internal.cell_data or "p" not in internal.cell_data:
        raise ValueError("OpenFOAM internal mesh is missing cell-centered U/p")
    cell_ids = np.asarray(internal.find_containing_cell(points), dtype=np.int64)
    valid = cell_ids >= 0
    state = np.zeros((points.shape[0], 4), dtype=np.float32)
    state[valid, :3] = np.asarray(internal.cell_data["U"])[cell_ids[valid]]
    state[valid, 3] = np.asarray(internal.cell_data["p"])[cell_ids[valid]]
    return state, valid


def wall_velocity_extension(points: np.ndarray, interval: Path, u_ref: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    directory = interval / "wall_velocity_gcl"
    centres = np.load(directory / "robot_face_centres.npy", mmap_mode="r")
    velocities = np.load(directory / "robot_face_velocities_exact_fk.npy", mmap_mode="r")
    if centres.shape != velocities.shape or centres.ndim != 2 or centres.shape[1] != 3:
        raise ValueError(f"invalid wall velocity arrays in {directory}")
    nearest = cKDTree(np.asarray(centres)).query(points, workers=-1)[1]
    return (np.asarray(velocities)[nearest] / u_ref).astype(np.float32)


def motion_at_times(root: Path, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    motion_path = root / "motion" / "walking_motion.npz"
    with np.load(motion_path) as motion:
        source_times = np.asarray(motion["times"])
        transforms = np.asarray(motion["transforms"])
    indices = np.searchsorted(source_times, times)
    if np.any(indices >= source_times.size) or not np.allclose(
        source_times[indices], times, atol=1.0e-12, rtol=0.0
    ):
        raise ValueError("requested CFD endpoint times are absent from walking_motion.npz")
    selected = transforms[indices]
    return selected.astype(np.float32), finite_difference_link_velocity(selected, times)


def write_dataset(
    args: argparse.Namespace,
    frame_ms: list[int],
    sources: list[dict],
    intervals: list[Path],
) -> dict:
    from scipy.spatial import cKDTree

    first_internal, first_robot, first_inlet = read_openfoam_frame(sources[0])
    cell_centres = np.asarray(first_internal.cell_centers().points)
    robot_tree = cKDTree(np.asarray(first_robot.points))
    distance = robot_tree.query(cell_centres, workers=-1)[0]
    bounds = np.asarray(first_robot.bounds).reshape(3, 2)
    nested_subset = None
    if args.nested_subset_points is None:
        point_indices = select_stratified_point_indices(
            cell_centres, distance, bounds, args.points, seed=args.seed
        )
    else:
        point_indices, nested_subset = select_nested_stratified_point_indices(
            cell_centres,
            distance,
            bounds,
            args.points,
            args.nested_subset_points,
            seed=args.seed,
        )
    points = cell_centres[point_indices].astype(np.float32)
    initial_distance = distance[point_indices]
    loss_weight = (1.0 + 3.0 * np.exp(-initial_distance / 0.25)).astype(np.float32)

    inlet_u = np.asarray(first_inlet.point_data["U"]).mean(axis=0)
    u_ref = float(np.linalg.norm(inlet_u))
    if not np.isfinite(u_ref) or u_ref <= 0:
        raise ValueError("could not infer a positive inflow speed")
    inflow_direction = inlet_u / u_ref
    times = np.asarray(frame_ms, dtype=np.float64) / 1000.0
    frames, points_count = len(frame_ms), points.shape[0]

    state_raw = np.zeros((frames, points_count, 4), dtype=np.float32)
    valid_mask = np.zeros((frames, points_count), dtype=np.uint8)
    fluid_mask = np.zeros_like(valid_mask)
    sdf = np.zeros((frames, points_count), dtype=np.float32)
    nearest_normal = np.zeros((frames, points_count, 3), dtype=np.float32)

    for frame, source in enumerate(sources):
        if frame == 0:
            internal, robot = first_internal, first_robot
        else:
            internal, robot, _ = read_openfoam_frame(source)
        state, valid = sample_state(points, internal)
        signed_distance, normals, fluid = robot_features(points, robot)
        state_raw[frame] = state
        valid_mask[frame] = valid
        fluid_mask[frame] = fluid
        sdf[frame] = signed_distance / args.l_ref
        nearest_normal[frame] = normals
        print(
            json.dumps(
                {
                    "frame": frame,
                    "time_s": float(times[frame]),
                    "valid_fraction": float(valid.mean()),
                    "fluid_fraction": float(fluid.mean()),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    wall_velocity = np.stack(
        [wall_velocity_extension(points, path, u_ref) for path in intervals], axis=0
    )
    boundary_feat = np.empty((frames - 1, points_count, 8), dtype=np.float32)
    for frame, dt in enumerate(np.diff(times)):
        boundary_feat[frame, :, 0] = sdf[frame]
        boundary_feat[frame, :, 1] = sdf[frame + 1] - sdf[frame]
        boundary_feat[frame, :, 2:5] = wall_velocity[frame]
        boundary_feat[frame, :, 5] = fluid_mask[frame]
        boundary_feat[frame, :, 6] = fluid_mask[frame + 1]
        boundary_feat[frame, :, 7] = dt * u_ref / args.l_ref

    query_xyz = points / args.l_ref
    static_fx = np.empty((frames, points_count, 11), dtype=np.float32)
    static_fx[:, :, :3] = query_xyz
    static_fx[:, :, 3] = sdf
    static_fx[:, :, 4:7] = nearest_normal
    static_fx[:, :, 7:10] = inflow_direction
    static_fx[:, :, 10] = u_ref / args.speed_normalization
    transforms, link_velocity = motion_at_times(args.source_root, times)

    active = valid_mask.astype(bool) & fluid_mask.astype(bool)
    exported_speed_max = float(np.linalg.norm(state_raw[:, :, :3], axis=2)[active].max())
    if args.max_export_speed is not None and exported_speed_max > args.max_export_speed:
        raise ValueError(
            f"exported speed {exported_speed_max:.6g} exceeds "
            f"--max-export-speed {args.max_export_speed:.6g}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing HDF5: {args.output}")
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    chunk_points = min(points_count, 8192)
    with h5py.File(temporary, "w") as handle:
        handle.attrs["schema_version"] = 1
        handle.attrs["diagnostic_only"] = True
        handle.attrs["training_data_eligible"] = False
        handle.attrs["quality_label"] = "legacy_coarse_mesh_cold_start"
        handle.attrs["state_channels"] = json.dumps(["Ux", "Uy", "Uz", "p_kinematic"])
        handle.attrs["source_root"] = str(args.source_root.resolve())
        handle.attrs["point_bank_seed"] = args.seed
        handle.attrs["u_ref_m_per_s"] = u_ref
        handle.attrs["l_ref_m"] = args.l_ref
        handle.create_dataset("points_world_m", data=points)
        handle.create_dataset("query_xyz_normalized", data=query_xyz.astype(np.float32))
        handle.create_dataset("times", data=times)
        handle.create_dataset(
            "state_raw", data=state_raw, compression="gzip", chunks=(1, chunk_points, 4)
        )
        handle.create_dataset("valid_mask", data=valid_mask, compression="gzip")
        handle.create_dataset("fluid_mask", data=fluid_mask, compression="gzip")
        handle.create_dataset("sdf", data=sdf, compression="gzip")
        handle.create_dataset("nearest_normal", data=nearest_normal, compression="gzip")
        handle.create_dataset("wall_velocity", data=wall_velocity, compression="gzip")
        handle.create_dataset("boundary_feat", data=boundary_feat, compression="gzip")
        handle.create_dataset("static_fx", data=static_fx, compression="gzip")
        handle.create_dataset("loss_weight", data=loss_weight)
        if nested_subset is not None:
            handle.create_dataset(
                f"nested_subset_indices_{args.nested_subset_points}", data=nested_subset
            )
        handle.create_dataset("link_transform", data=transforms, compression="gzip")
        handle.create_dataset("link_velocity", data=link_velocity, compression="gzip")
    temporary.replace(args.output)

    endpoint_sources = []
    for source in sources:
        endpoint_sources.append(
            {
                "time_ms": source["time_ms"],
                "case": str(Path(source["case"]).resolve()),
                "U": str(source["U"]),
                "U_sha256": sha256_file(source["U"]),
                "p": str(source["p"]),
                "p_sha256": sha256_file(source["p"]),
            }
        )
    interval_sources = []
    for path in intervals:
        summary = path / "interval_summary.json"
        interval_sources.append(
            {
                "path": str(path.resolve()),
                "summary": str(summary.resolve()),
                "summary_sha256": sha256_file(summary),
                "legacy_offset_bridge": "legacy_offset_bridge" in path.name,
            }
        )
    return {
        "status": "exported",
        "diagnostic_only": True,
        "training_data_eligible": False,
        "reason": "legacy coarse mesh and cold-start sequence; one-batch integration test only",
        "hdf5": str(args.output.resolve()),
        "hdf5_sha256": sha256_file(args.output),
        "frames": frames,
        "transitions": frames - 1,
        "points": points_count,
        "nested_subset_points": args.nested_subset_points,
        "state_channels": ["Ux", "Uy", "Uz", "p_kinematic"],
        "u_ref_m_per_s": u_ref,
        "exported_speed_max_m_per_s": exported_speed_max,
        "inflow_direction": inflow_direction.tolist(),
        "active_fraction_by_frame": np.mean(valid_mask.astype(bool) & fluid_mask.astype(bool), axis=1).tolist(),
        "endpoint_sources": endpoint_sources,
        "interval_sources": interval_sources,
    }


def main() -> None:
    args = parse_args()
    args.source_root = args.source_root.resolve()
    args.output = args.output.resolve()
    if args.start_ms < 0 or args.end_ms <= args.start_ms or args.stride_ms <= 0:
        raise ValueError("start/end/stride milliseconds are invalid")
    if (args.end_ms - args.start_ms) % args.stride_ms:
        raise ValueError("end_ms-start_ms must be divisible by stride_ms")
    if args.points <= 0 or args.l_ref <= 0 or args.speed_normalization <= 0:
        raise ValueError("points, l-ref, and speed-normalization must be positive")
    if args.nested_subset_points is not None and not 0 < args.nested_subset_points <= args.points:
        raise ValueError("nested-subset-points must be in [1, points]")
    frame_ms = list(range(args.start_ms, args.end_ms + 1, args.stride_ms))
    sources, intervals = frame_sources(args.source_root, frame_ms)
    report = write_dataset(args, frame_ms, sources, intervals)
    shape = validate_trajectory_hdf5(args.output)
    if (shape.frames, shape.points, shape.state_dim) != (
        len(frame_ms),
        args.points,
        4,
    ):
        raise RuntimeError(f"unexpected exported shape: {shape}")
    report_path = args.output.with_suffix(".audit.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
