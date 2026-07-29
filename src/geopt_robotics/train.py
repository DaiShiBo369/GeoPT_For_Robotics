from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from .modeling import (build_model, fit_normalizers, load_pretrained_backbone,
                       make_loader, manifest_rows, seed_everything)


def _relative_l2(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    numerator = torch.linalg.vector_norm(prediction - target, dim=(1, 2))
    denominator = torch.linalg.vector_norm(target, dim=(1, 2)).clamp_min(1e-12)
    return (numerator / denominator).mean()


def validate_training_manifest(config: dict) -> None:
    if "pose_dataset" not in config:
        return
    path = Path(config["run_root"]) / "dataset/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = manifest["cases"]
    counts = {
        split: sum(row["split"] == split for row in rows)
        for split in ("train", "validation", "test")
    }
    if len(rows) != 20 or counts != {"train": 14, "validation": 2, "test": 4}:
        raise RuntimeError(f"Training requires the complete 20-pose 14/2/4 manifest; found {len(rows)}, {counts}")
    keys = [(row["robot"], int(row["phase"])) for row in rows]
    hashes = [row["geometry_sha256"] for row in rows]
    if len(set(keys)) != 20 or len(set(hashes)) != 20:
        raise RuntimeError("Training manifest contains a duplicate pose key or geometry")


def train_one(config: dict, task: str, initialization: str, seed: int) -> dict:
    if task not in ("volume", "surface"):
        raise ValueError("task must be volume or surface")
    if initialization not in ("pretrained", "scratch"):
        raise ValueError("initialization must be pretrained or scratch")
    validate_training_manifest(config)
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_rows = manifest_rows(config, "train")
    validation_rows = manifest_rows(config, "validation")
    normalizers = fit_normalizers(train_rows, task, int(config["dataset"]["train_points"]), seed)
    train_loader = make_loader(train_rows, task, config, seed, normalizers, True)
    validation_loader = make_loader(validation_rows, task, config, seed, normalizers, False)
    model = build_model(config)
    pretrained = None
    if initialization == "pretrained":
        pretrained = load_pretrained_backbone(model, config["model"]["pretrained"],
                                               config["model"].get("pretrained_sha256"))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["model"]["learning_rate"]),
                                  weight_decay=float(config["model"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(config["model"]["epochs"]))
    y_mean = torch.as_tensor(normalizers["y_mean"], device=device)
    y_std = torch.as_tensor(normalizers["y_std"], device=device)
    output = Path(config["run_root"]) / "models" / task / initialization / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    stale = 0
    history = []
    cumulative_seconds = 0.0
    history_path = output / "history.json"
    for epoch in range(int(config["model"]["epochs"])):
        epoch_started = time.perf_counter()
        model.train()
        train_losses = []
        for position, features, target, _ in train_loader:
            position, features, target = position.to(device), features.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(position, features)
            loss = torch.mean((prediction - target) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach()))
        scheduler.step()
        model.eval()
        validation_losses = []
        with torch.no_grad():
            for position, features, target, _ in validation_loader:
                prediction = model(position.to(device), features.to(device))
                prediction = prediction * y_std + y_mean
                physical_target = target.to(device) * y_std + y_mean
                validation_losses.append(float(_relative_l2(prediction, physical_target)))
        validation_loss = float(np.mean(validation_losses))
        epoch_seconds = time.perf_counter() - epoch_started
        cumulative_seconds += epoch_seconds
        history.append({"epoch": epoch + 1, "train_mse": float(np.mean(train_losses)),
                        "validation_relative_l2": validation_loss,
                        "epoch_seconds": epoch_seconds, "cumulative_seconds": cumulative_seconds,
                        "learning_rate": float(scheduler.get_last_lr()[0])})
        temporary = history_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(history, indent=2), encoding="utf-8")
        temporary.replace(history_path)
        if validation_loss < best:
            best, stale = validation_loss, 0
            torch.save({"model": model.state_dict(), "normalizers": normalizers,
                        "task": task, "initialization": initialization, "seed": seed,
                        "epoch": epoch + 1, "pretrained": pretrained}, output / "best.pt")
        else:
            stale += 1
            if stale >= int(config["model"]["patience"]):
                break
    result = {"task": task, "initialization": initialization, "seed": seed,
              "device": str(device), "best_validation_relative_l2": best,
              "epochs_completed": len(history), "training_seconds": cumulative_seconds,
              "checkpoint": str(output / "best.pt")}
    (output / "train_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train_matrix(config: dict, task: str | None = None, initialization: str | None = None,
                 seed: int | None = None) -> list[dict]:
    tasks = [task] if task else ["volume", "surface"]
    initializations = [initialization] if initialization else ["pretrained", "scratch"]
    seeds = [seed] if seed is not None else config["model"]["seeds"]
    return [train_one(config, current_task, current_init, int(current_seed))
            for current_task in tasks for current_init in initializations for current_seed in seeds]
