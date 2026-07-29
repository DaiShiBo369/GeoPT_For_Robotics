from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .modeling import build_model, make_loader, manifest_rows, seed_everything


def _openfoam_seconds(config: dict, case_id: str, row: dict | None = None) -> float | None:
    case = Path(row["source_case"]) if row and row.get("source_case") else Path(config["run_root"]) / "cases" / case_id
    log = case / "logs/simpleFoam.log"
    if not log.exists():
        return None
    values = [float(value) for value in re.findall(r"ClockTime = ([0-9.]+) s", log.read_text(errors="replace"))]
    if not values:
        return None
    # ClockTime is cumulative within one solver invocation and resets on continuation.
    total = 0.0
    previous = values[0]
    for value in values[1:]:
        if value < previous:
            total += previous
        previous = value
    return total + previous


def _metrics(prediction: np.ndarray, target: np.ndarray, task: str) -> dict:
    error = prediction - target
    result = {
        "mae_channels": np.mean(np.abs(error), axis=0).tolist(),
        "rmse_channels": np.sqrt(np.mean(error ** 2, axis=0)).tolist(),
        "relative_l2": float(np.linalg.norm(error) / max(np.linalg.norm(target), 1e-12)),
    }
    if task == "volume":
        speed_pred = np.linalg.norm(prediction[:, :3], axis=1)
        speed_true = np.linalg.norm(target[:, :3], axis=1)
        result["speed_mae_m_s"] = float(np.mean(np.abs(speed_pred - speed_true)))
        result["velocity_relative_l2"] = float(
            np.linalg.norm(error[:, :3]) / max(np.linalg.norm(target[:, :3]), 1e-12)
        )
        result["pressure_rmse_pa"] = float(np.sqrt(np.mean(error[:, 3] ** 2)))
    return result


def _surface_forces(prediction: np.ndarray, target: np.ndarray, row: dict) -> dict:
    with np.load(row["path"]) as data:
        normals = np.asarray(data["surface_normals"])
        areas = np.asarray(data["surface_areas"])
        weight = float(data["surface_sampling_weight"])
    def integrate(values):
        pressure = -values[:, :1] * normals
        traction = values[:, 1:4]
        return weight * np.sum((pressure + traction) * areas[:, None], axis=0)
    predicted_force = integrate(prediction)
    true_force = integrate(target)
    return {"predicted_force_n": predicted_force.tolist(), "openfoam_force_n": true_force.tolist(),
            "force_error_n": (predicted_force - true_force).tolist(),
            "drag_relative_error": float(abs(predicted_force[0] - true_force[0]) / max(abs(true_force[0]), 1e-12))}


def evaluate_one(config: dict, task: str, initialization: str, seed: int) -> dict:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(config["run_root"]) / "models" / task / initialization / f"seed_{seed}/best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    normalizers = checkpoint["normalizers"]
    rows = manifest_rows(config, "test")
    loader = make_loader(rows, task, config, seed, normalizers, False, full=True)
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    y_mean = torch.as_tensor(normalizers["y_mean"], device=device)
    y_std = torch.as_tensor(normalizers["y_std"], device=device)
    cases = []
    with torch.no_grad():
        for (position, features, target, case_ids), row in zip(loader, rows):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            prediction = model(position.to(device), features.to(device)) * y_std + y_mean
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            prediction_np = prediction.squeeze(0).cpu().numpy()
            target_np = target.squeeze(0).numpy() * normalizers["y_std"] + normalizers["y_mean"]
            case_result = {"case_id": case_ids[0], "points": len(prediction_np),
                           "inference_seconds": elapsed, **_metrics(prediction_np, target_np, task)}
            openfoam_seconds = _openfoam_seconds(config, case_ids[0], row)
            case_result["openfoam_seconds"] = openfoam_seconds
            case_result["inference_speedup"] = openfoam_seconds / elapsed if openfoam_seconds else None
            if task == "surface":
                case_result.update(_surface_forces(prediction_np, target_np, row))
            prediction_dir = Path(config["run_root"]) / "predictions" / task / initialization / f"seed_{seed}"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(prediction_dir / f"{case_ids[0]}.npz", prediction=prediction_np, target=target_np)
            cases.append(case_result)
    output = Path(config["run_root"]) / "metrics" / task / initialization / f"seed_{seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {"task": task, "initialization": initialization, "seed": seed,
               "mean_relative_l2": float(np.mean([row["relative_l2"] for row in cases])), "cases": cases}
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_matrix(config: dict, task: str | None = None, initialization: str | None = None,
                    seed: int | None = None) -> list[dict]:
    tasks = [task] if task else ["volume", "surface"]
    initializations = [initialization] if initialization else ["pretrained", "scratch"]
    seeds = [seed] if seed is not None else config["model"]["seeds"]
    return [evaluate_one(config, current_task, current_init, int(current_seed))
            for current_task in tasks for current_init in initializations for current_seed in seeds]
