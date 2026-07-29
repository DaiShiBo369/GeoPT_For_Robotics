from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _case_surface_points(config: dict, case_id: str) -> np.ndarray:
    manifest_path = Path(config["run_root"]) / "dataset/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    row = next((row for row in manifest["cases"] if row["case_id"] == case_id), None)
    if row is None:
        raise RuntimeError(f"Case {case_id} is missing from {manifest_path}")
    source = Path(row["source_case"]) / "constant/triSurface/robot.obj"
    if not source.is_file():
        raise RuntimeError(f"CFD surface is missing: {source}")
    import trimesh
    mesh = trimesh.load_mesh(source, force="mesh", process=False)
    return np.asarray(mesh.vertices, dtype=np.float32)


def _scatter_triplet(points: np.ndarray, truth: np.ndarray, prediction: np.ndarray,
                     labels: tuple[str, str], title: str, output: Path,
                     prediction_name: str) -> None:
    error = np.abs(prediction - truth)
    common_min = float(min(truth.min(), prediction.min()))
    common_max = float(max(truth.max(), prediction.max()))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for axis, values, name in zip(
        axes, (truth, prediction, error), ("OpenFOAM", prediction_name, "Absolute error")
    ):
        limits = {} if name == "Absolute error" else {"vmin": common_min, "vmax": common_max}
        image = axis.scatter(points[:, 0], points[:, 1], c=values, s=2, rasterized=True, **limits)
        axis.set_title(name)
        axis.set_xlabel(labels[0])
        axis.set_ylabel(labels[1])
        axis.set_aspect("equal", adjustable="box")
        figure.colorbar(image, ax=axis, shrink=0.8)
    figure.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def visualize_case(config: dict, task: str, initialization: str, seed: int, case_id: str) -> list[Path]:
    prediction_name = "GeoPT-pretrained" if initialization == "pretrained" else "Transolver-scratch"
    dataset_path = Path(config["run_root"]) / "dataset" / f"{case_id}.npz"
    prediction_path = Path(config["run_root"]) / "predictions" / task / initialization / f"seed_{seed}/{case_id}.npz"
    with np.load(dataset_path) as data, np.load(prediction_path) as result:
        prediction = np.asarray(result["prediction"])
        truth = np.asarray(result["target"])
        if task == "volume":
            points = np.asarray(data["volume_points"])
            z_mid = np.median(points[:, 2])
            thickness = max(np.ptp(points[:, 2]) * 0.015, 0.01)
            selected = np.abs(points[:, 2] - z_mid) <= thickness
            plane = points[selected][:, :2]
            truth_speed = np.linalg.norm(truth[selected, :3], axis=1)
            prediction_speed = np.linalg.norm(prediction[selected, :3], axis=1)
            channels = [(truth_speed, prediction_speed, "Velocity magnitude (m/s)", "speed"),
                        (truth[selected, 3], prediction[selected, 3], "Pressure (Pa)", "pressure")]
            labels = ("x (m)", "y (m)")
        else:
            points = np.asarray(data["surface_points"])
            plane = points[:, [0, 2]]
            channels = [(truth[:, 0], prediction[:, 0], "Surface pressure (Pa)", "pressure"),
                        (np.linalg.norm(truth[:, 1:4], axis=1), np.linalg.norm(prediction[:, 1:4], axis=1),
                         "Wall shear magnitude (Pa)", "shear")]
            labels = ("x (m)", "z (m)")
        outputs = []
        for true_values, predicted_values, title, field in channels:
            output = Path(config["run_root"]) / "figures" / task / initialization / f"seed_{seed}/{case_id}_{field}.png"
            _scatter_triplet(plane, true_values, predicted_values, labels, f"{case_id}: {title}", output,
                             prediction_name)
            outputs.append(output)
    return outputs


def visualize_all(config: dict) -> list[Path]:
    outputs = []
    prediction_root = Path(config["run_root"]) / "predictions"
    for path in prediction_root.glob("*/*/seed_*/*.npz"):
        task, initialization, seed_dir, filename = path.parts[-4:]
        seed = int(seed_dir.removeprefix("seed_"))
        outputs.extend(visualize_case(config, task, initialization, seed, Path(filename).stem))
    return outputs


def _error_values(config: dict, task: str, initialization: str, seed: int, case_id: str) -> dict:
    prediction_name = "GeoPT-pretrained" if initialization == "pretrained" else "Transolver-scratch"
    dataset_path = Path(config["run_root"]) / "dataset" / f"{case_id}.npz"
    prediction_path = (Path(config["run_root"]) / "predictions" / task / initialization
                       / f"seed_{seed}/{case_id}.npz")
    with np.load(dataset_path) as data, np.load(prediction_path) as result:
        prediction = np.asarray(result["prediction"])
        truth = np.asarray(result["target"])
        if task == "volume":
            points = np.asarray(data["volume_points"])
            surface = _case_surface_points(config, case_id)
            bounds = np.asarray([surface.min(axis=0), surface.max(axis=0)])
            height = max(float(np.ptp(bounds[:, 2])), 1e-6)
            thickness = max(float(np.ptp(bounds[:, 1])) * 0.10, 0.02)
            selected = (
                (np.abs(points[:, 1] - np.median(surface[:, 1])) <= thickness)
                & (points[:, 0] >= bounds[0, 0] - 3.0 * height)
                & (points[:, 0] <= bounds[1, 0] + height)
                & (points[:, 2] >= bounds[0, 2] - 0.5 * height)
                & (points[:, 2] <= bounds[1, 2] + 0.5 * height)
            )
            if np.count_nonzero(selected) < 100:
                raise RuntimeError(f"Too few points in the vertical error-map slice for {case_id}")
            return {
                "points": points[selected][:, [0, 2]],
                "primary": np.linalg.norm(prediction[selected, :3] - truth[selected, :3], axis=1),
                "secondary": prediction[selected, 3] - truth[selected, 3],
                "primary_label": "Velocity vector error (m/s)",
                "secondary_label": f"Pressure error: {prediction_name} - OpenFOAM (Pa)",
                "labels": ("x (m)", "z (m)"),
            }
        points = np.asarray(data["surface_points"])
        return {
            "points": points[:, [0, 2]],
            "primary": np.abs(prediction[:, 0] - truth[:, 0]),
            "secondary": np.linalg.norm(prediction[:, 1:4] - truth[:, 1:4], axis=1),
            "primary_label": "Absolute pressure error (Pa)",
            "secondary_label": "Wall-shear vector error (Pa)",
            "labels": ("x (m)", "z (m)"),
        }


def visualize_error_maps(config: dict, task: str, initialization: str, seed: int,
                         case_id: str | None = None) -> list[Path]:
    prediction_name = "GeoPT-pretrained" if initialization == "pretrained" else "Transolver-scratch"
    prediction_dir = Path(config["run_root"]) / "predictions" / task / initialization / f"seed_{seed}"
    case_ids = [case_id] if case_id else sorted(path.stem for path in prediction_dir.glob("*.npz"))
    if not case_ids:
        raise RuntimeError(f"No predictions found under {prediction_dir}")
    rows = {current: _error_values(config, task, initialization, seed, current) for current in case_ids}
    primary_limit = float(np.percentile(np.concatenate([row["primary"] for row in rows.values()]), 99))
    if task == "volume":
        secondary_limit = float(np.percentile(
            np.abs(np.concatenate([row["secondary"] for row in rows.values()])), 99
        ))
    else:
        secondary_limit = float(np.percentile(
            np.concatenate([row["secondary"] for row in rows.values()]), 99
        ))
    outputs = []
    for current, row in rows.items():
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
        primary = axes[0].scatter(row["points"][:, 0], row["points"][:, 1], c=row["primary"],
                                  s=2, cmap="magma", vmin=0, vmax=max(primary_limit, 1e-12),
                                  rasterized=True)
        secondary_kwargs = ({"cmap": "coolwarm", "vmin": -max(secondary_limit, 1e-12),
                             "vmax": max(secondary_limit, 1e-12)} if task == "volume" else
                            {"cmap": "magma", "vmin": 0, "vmax": max(secondary_limit, 1e-12)})
        secondary = axes[1].scatter(row["points"][:, 0], row["points"][:, 1], c=row["secondary"],
                                    s=2, rasterized=True, **secondary_kwargs)
        for axis, label in zip(axes, (row["primary_label"], row["secondary_label"])):
            axis.set_title(label)
            axis.set_xlabel(row["labels"][0])
            axis.set_ylabel(row["labels"][1])
            axis.set_aspect("equal", adjustable="box")
        axes[0].text(0.02, 0.98, f"MAE = {np.mean(row['primary']):.3g}", transform=axes[0].transAxes,
                     va="top", bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
        axes[1].text(0.02, 0.98, f"RMSE = {np.sqrt(np.mean(row['secondary'] ** 2)):.3g}",
                     transform=axes[1].transAxes, va="top",
                     bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
        figure.colorbar(primary, ax=axes[0], shrink=0.82)
        figure.colorbar(secondary, ax=axes[1], shrink=0.82)
        figure.suptitle(f"{current}: {prediction_name} error map (99th-percentile color limits)")
        output = (Path(config["run_root"]) / "figures" / task / initialization / f"seed_{seed}"
                  / f"{current}_error_map.png")
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=200)
        plt.close(figure)
        outputs.append(output)
    return outputs


def _volume_error_3d_data(config: dict, initialization: str, seed: int, case_id: str) -> dict:
    dataset_path = Path(config["run_root"]) / "dataset" / f"{case_id}.npz"
    prediction_path = (Path(config["run_root"]) / "predictions/volume" / initialization
                       / f"seed_{seed}/{case_id}.npz")
    with np.load(dataset_path) as data, np.load(prediction_path) as result:
        points = np.asarray(data["volume_points"])
        features = np.asarray(data["volume_x"])
        prediction = np.asarray(result["prediction"])
        truth = np.asarray(result["target"])
    surface = _case_surface_points(config, case_id)
    direction = features[0, 7:10].astype(float)
    direction /= max(np.linalg.norm(direction), 1e-12)
    surface_bounds = np.asarray([surface.min(axis=0), surface.max(axis=0)])
    centre = surface_bounds.mean(axis=0)
    length = float(np.ptp(surface_bounds[:, 2]))
    relative = points - centre
    streamwise = relative @ direction
    transverse = relative - streamwise[:, None] * direction
    selected = ((streamwise > -0.75 * length) & (streamwise < 2.5 * length)
                & (np.linalg.norm(transverse, axis=1) < 0.9 * length))
    indices = np.flatnonzero(selected)
    if len(indices) > 50_000:
        rng = np.random.default_rng(20260720)
        indices = rng.choice(indices, 50_000, replace=False)
    return {
        "points": points[indices],
        "velocity_error": np.linalg.norm(prediction[indices, :3] - truth[indices, :3], axis=1),
        "pressure_error": prediction[indices, 3] - truth[indices, 3],
        "direction": direction,
        "centre": centre,
        "length": length,
        "surface": surface,
    }


def visualize_error_maps_3d(config: dict, initialization: str, seed: int,
                            case_id: str | None = None) -> list[Path]:
    prediction_name = "GeoPT-pretrained" if initialization == "pretrained" else "Transolver-scratch"
    prediction_dir = Path(config["run_root"]) / "predictions/volume" / initialization / f"seed_{seed}"
    case_ids = [case_id] if case_id else sorted(path.stem for path in prediction_dir.glob("*.npz"))
    if not case_ids:
        raise RuntimeError(f"No volume predictions found under {prediction_dir}")
    rows = {current: _volume_error_3d_data(config, initialization, seed, current)
            for current in case_ids}
    velocity_limit = float(np.percentile(
        np.concatenate([row["velocity_error"] for row in rows.values()]), 99
    ))
    pressure_limit = float(np.percentile(
        np.abs(np.concatenate([row["pressure_error"] for row in rows.values()])), 99
    ))
    outputs = []
    for current, row in rows.items():
        surface = row["surface"]
        if len(surface) > 18_000:
            rng = np.random.default_rng(20260720)
            surface = surface[rng.choice(len(surface), 18_000, replace=False)]
        figure = plt.figure(figsize=(16, 7.2), constrained_layout=True)
        axes = [figure.add_subplot(1, 2, index + 1, projection="3d") for index in range(2)]
        panels = (
            (row["velocity_error"], "Velocity vector error (m/s)", "magma",
             (0, max(velocity_limit, 1e-12))),
            (row["pressure_error"], f"Pressure error: {prediction_name} - OpenFOAM (Pa)", "coolwarm",
             (-max(pressure_limit, 1e-12), max(pressure_limit, 1e-12))),
        )
        for axis, (values, title, cmap, clim) in zip(axes, panels):
            axis.scatter(surface[:, 0], surface[:, 1], surface[:, 2], c="#777777", s=0.35,
                         alpha=0.16, depthshade=False, rasterized=True)
            image = axis.scatter(row["points"][:, 0], row["points"][:, 1], row["points"][:, 2],
                                 c=values, s=1.2, alpha=0.58, cmap=cmap, vmin=clim[0], vmax=clim[1],
                                 depthshade=False, rasterized=True)
            axis.set_title(title, pad=12)
            axis.set_xlabel("x (m)")
            axis.set_ylabel("y (m)")
            axis.set_zlabel("z (m)")
            axis.view_init(elev=22, azim=-120)
            lower = np.percentile(row["points"], 1, axis=0)
            upper = np.percentile(row["points"], 99, axis=0)
            axis.set_xlim(lower[0], upper[0])
            axis.set_ylim(lower[1], upper[1])
            axis.set_zlim(lower[2], upper[2])
            axis.set_box_aspect(np.maximum(upper - lower, 1e-6))
            figure.colorbar(image, ax=axis, shrink=0.67, pad=0.08)
        figure.suptitle(f"{current}: 3D {prediction_name} error map (gray: robot surface)", fontsize=16)
        output = (Path(config["run_root"]) / "figures/volume" / initialization / f"seed_{seed}"
                  / f"{current}_error_map_3d.png")
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=180)
        plt.close(figure)
        outputs.append(output)
    return outputs
