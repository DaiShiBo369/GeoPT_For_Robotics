#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image


RUN_ROOT = Path("/essfs10/daishibo/data/geopt_robotics_runs/h1_g1_20pose_v1")
SEEDS = (17, 29, 43)
INITIALIZATIONS = ("pretrained", "scratch")
SPLITS = {"train": 14, "validation": 2, "test": 4}
PRETRAINED_SHA256 = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_image(path: Path) -> None:
    require(path.is_file(), f"Missing image: {path}")
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        values = np.asarray(image.convert("RGB"))
    require(min(values.shape[:2]) >= 500, f"Image is too small: {path} {values.shape}")
    require(float(values.std()) > 5.0, f"Image appears blank: {path}")


def main() -> None:
    inventory = load_json(RUN_ROOT / "audit/pose_cfd_inventory.json")
    rows = inventory["rows"]
    require(inventory["expected_case_count"] == 20, "Expected case count is not 20")
    require(inventory["actual_case_count"] == 20, "Actual case count is not 20")
    require(inventory["training_ready_count"] == 20, "Not all CFD cases are training-ready")
    require(not inventory["missing_case_ids"] and not inventory["unexpected_case_ids"],
            "Missing or unexpected CFD cases")
    require(not inventory["duplicate_logical_keys"], "Duplicate logical CFD keys")
    require(all(not value for value in inventory["duplicate_content_hashes"].values()),
            "Duplicate CFD content hashes")
    require(all(row["mesh_ready"] and row["cfd_completed"] and row["converged"]
                and row["latest_time"] == 500 and all(row["fields_present"].values())
                for row in rows), "A CFD case failed readiness checks")

    manifest = load_json(RUN_ROOT / "dataset/manifest.json")
    cases = manifest["cases"]
    require(len(cases) == 20, "Dataset manifest does not contain 20 cases")
    require(Counter(row["split"] for row in cases) == SPLITS, "Dataset split is not 14/2/4")
    require(Counter(row["robot"] for row in cases) == {
        "Unitree_H1_h1": 10, "Unitree_G1_g1_29dof": 10,
    }, "Robot counts are not balanced")
    require(len({(row["robot"], row["phase"]) for row in cases}) == 20,
            "Dataset has duplicate robot/phase keys")
    require(len({row["geometry_sha256"] for row in cases}) == 20,
            "Dataset has duplicate geometry hashes")
    for robot in {row["robot"] for row in cases}:
        require(Counter(row["split"] for row in cases if row["robot"] == robot)
                == {"train": 7, "validation": 1, "test": 2},
                f"Per-robot split is invalid for {robot}")
    for row in cases:
        path = Path(row["path"])
        require(sha256(path) == row["dataset_sha256"], f"Dataset hash mismatch: {path}")
        with np.load(path) as data:
            require(data["volume_x"].shape == (120_000, 11), f"Bad input shape: {path}")
            require(data["volume_y"].shape == (120_000, 4), f"Bad target shape: {path}")
            require(np.isfinite(data["volume_x"]).all() and np.isfinite(data["volume_y"]).all(),
                    f"Non-finite dataset values: {path}")
            require(str(data["geometry_sha256"]) == row["geometry_sha256"],
                    f"Geometry metadata mismatch: {path}")

    test_ids = {row["case_id"] for row in cases if row["split"] == "test"}
    histories = {}
    state_signature = None
    for initialization in INITIALIZATIONS:
        for seed in SEEDS:
            model_dir = RUN_ROOT / f"models/volume/{initialization}/seed_{seed}"
            history = load_json(model_dir / "history.json")
            histories[(initialization, seed)] = history
            require([row["epoch"] for row in history] == list(range(1, len(history) + 1)),
                    f"Non-contiguous epochs: {initialization} {seed}")
            required = {"epoch", "train_mse", "validation_relative_l2", "epoch_seconds",
                        "cumulative_seconds", "learning_rate"}
            require(all(required <= row.keys() for row in history),
                    f"Missing epoch fields: {initialization} {seed}")
            require(np.isfinite([[row[key] for key in required - {"epoch"}]
                                 for row in history]).all(),
                    f"Non-finite history: {initialization} {seed}")
            require(all(left["cumulative_seconds"] < right["cumulative_seconds"]
                        for left, right in zip(history, history[1:])),
                    f"Non-monotonic timing: {initialization} {seed}")
            best = min(history, key=lambda row: row["validation_relative_l2"])
            summary = load_json(model_dir / "train_summary.json")
            require(summary["epochs_completed"] == len(history), "Epoch summary mismatch")
            require(np.isclose(summary["best_validation_relative_l2"],
                               best["validation_relative_l2"]), "Best validation mismatch")
            checkpoint = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
            require(checkpoint["epoch"] == best["epoch"], "Checkpoint epoch is not the best epoch")
            require(checkpoint["initialization"] == initialization and checkpoint["seed"] == seed,
                    "Checkpoint identity mismatch")
            signature = tuple((key, tuple(value.shape)) for key, value in checkpoint["model"].items())
            state_signature = signature if state_signature is None else state_signature
            require(signature == state_signature, "Model architecture differs between runs")
            if initialization == "pretrained":
                metadata = checkpoint["pretrained"]
                require(metadata["sha256"] == PRETRAINED_SHA256, "Pretrained SHA256 mismatch")
                require(metadata["loaded_tensors"] == 165 and metadata["source_tensors"] == 169,
                        "Unexpected pretrained tensor count")
                require(metadata["excluded"] == ["mlp2", "ln_3"], "Unexpected excluded heads")
            else:
                require(checkpoint["pretrained"] is None, "Scratch run contains pretrained metadata")

            metrics = load_json(RUN_ROOT / f"metrics/volume/{initialization}/seed_{seed}.json")
            require({row["case_id"] for row in metrics["cases"]} == test_ids,
                    f"Test case mismatch: {initialization} {seed}")
            for row in metrics["cases"]:
                require(row["points"] == 120_000, "Metric point count mismatch")
                require(all(np.isfinite(row[key]) for key in
                            ("relative_l2", "velocity_relative_l2", "speed_mae_m_s",
                             "pressure_rmse_pa", "inference_seconds", "inference_speedup")),
                        "Non-finite evaluation metric")
                prediction = RUN_ROOT / f"predictions/volume/{initialization}/seed_{seed}/{row['case_id']}.npz"
                with np.load(prediction) as data:
                    require(data["prediction"].shape == (120_000, 4)
                            and data["target"].shape == (120_000, 4),
                            f"Prediction shape mismatch: {prediction}")
                    require(np.isfinite(data["prediction"]).all() and np.isfinite(data["target"]).all(),
                            f"Non-finite prediction: {prediction}")

    csv_path = RUN_ROOT / "metrics/convergence/epoch_losses.csv"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    expected_epoch_rows = sum(len(history) for history in histories.values())
    require(len(csv_rows) == expected_epoch_rows, "Epoch CSV row count mismatch")
    require(Counter((row["initialization"], int(row["seed"])) for row in csv_rows)
            == Counter({key: len(value) for key, value in histories.items()}),
            "Epoch CSV run counts mismatch")

    verify_image(RUN_ROOT / "figures/convergence/pose_convergence.png")
    require((RUN_ROOT / "figures/convergence/pose_convergence.pdf").stat().st_size > 1_000,
            "Convergence PDF is missing or empty")
    maps_2d = sorted((RUN_ROOT / "figures/volume").glob("*/seed_17/*_error_map.png"))
    maps_3d = sorted((RUN_ROOT / "figures/volume").glob("*/seed_17/*_error_map_3d.png"))
    require(len(maps_2d) == 8 and len(maps_3d) == 8, "Expected 8 2D and 8 3D error maps")
    for path in maps_2d + maps_3d:
        verify_image(path)

    report = RUN_ROOT / "H1_G1_POSE_GENERALIZATION_REPORT_ZH.md"
    require(report.is_file() and "## 主要结论" in report.read_text(encoding="utf-8"),
            "Final report is missing or incomplete")
    require((RUN_ROOT / "EXPERIMENT_COMPLETE").is_file(), "Completion marker is missing")
    require(load_json(RUN_ROOT / "experiment_status.json")["state"] == "completed",
            "Experiment status is not completed")

    result = {
        "status": "passed",
        "cfd_cases": len(rows),
        "dataset_cases": len(cases),
        "split_counts": SPLITS,
        "training_runs": len(histories),
        "epoch_rows": expected_epoch_rows,
        "test_metric_rows": 6 * len(test_ids),
        "prediction_files": 6 * len(test_ids),
        "error_maps_2d": len(maps_2d),
        "error_maps_3d": len(maps_3d),
        "report": str(report),
    }
    output = RUN_ROOT / "COMPLETION_AUDIT.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    markdown = RUN_ROOT / "COMPLETION_AUDIT.md"
    markdown.write_text(
        "# H1/G1 20-Pose Experiment Completion Audit\n\n"
        + "All completion checks passed.\n\n"
        + "```json\n" + json.dumps(result, indent=2) + "\n```\n",
        encoding="ascii",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
