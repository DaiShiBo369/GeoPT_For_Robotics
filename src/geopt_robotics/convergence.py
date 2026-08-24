from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INITIALIZATIONS = ("pretrained", "scratch")
THRESHOLDS = (0.50, 0.40, 0.35, 0.30)


def _load_history(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    required = {"epoch", "train_mse", "validation_relative_l2"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError(f"Incomplete training history: {path}")
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, len(rows) + 1)):
        raise ValueError(f"Epochs are not contiguous in {path}")
    return rows


def _first_epoch(rows: list[dict], threshold: float) -> int | None:
    return next(
        (int(row["epoch"]) for row in rows
         if float(row["validation_relative_l2"]) <= threshold),
        None,
    )


def summarize_histories(histories: dict[str, list[dict]]) -> dict:
    common_epochs = min(len(rows) for rows in histories.values())
    runs = {}
    for initialization, rows in histories.items():
        best = min(rows, key=lambda row: float(row["validation_relative_l2"]))
        runs[initialization] = {
            "epochs_completed": len(rows),
            "best_epoch": int(best["epoch"]),
            "best_validation_relative_l2": float(best["validation_relative_l2"]),
            "final_train_mse": float(rows[-1]["train_mse"]),
            "final_validation_relative_l2": float(rows[-1]["validation_relative_l2"]),
            "mean_validation_relative_l2_common_epochs": float(np.mean([
                float(row["validation_relative_l2"]) for row in rows[:common_epochs]
            ])),
            "epochs_to_threshold": {
                f"{threshold:.2f}": _first_epoch(rows, threshold) for threshold in THRESHOLDS
            },
        }
    scratch_best = runs["scratch"]["best_validation_relative_l2"]
    pretrained_to_scratch_best = _first_epoch(histories["pretrained"], scratch_best)
    scratch_to_scratch_best = _first_epoch(histories["scratch"], scratch_best)
    return {
        "common_epoch_horizon": common_epochs,
        "runs": runs,
        "scratch_best_target": scratch_best,
        "epochs_to_scratch_best_target": {
            "pretrained": pretrained_to_scratch_best,
            "scratch": scratch_to_scratch_best,
        },
        "pretrained_epoch_reduction_to_scratch_best_percent": (
            100.0 * (scratch_to_scratch_best - pretrained_to_scratch_best)
            / scratch_to_scratch_best
        ),
        "pretrained_convergence_speedup_to_scratch_best": (
            scratch_to_scratch_best / pretrained_to_scratch_best
        ),
    }


def _moving_average(values: np.ndarray, window: int = 10) -> np.ndarray:
    if len(values) < window:
        return values.copy()
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def plot_convergence(config: dict, task: str = "volume", seed: int = 17) -> dict:
    run_root = Path(config["run_root"])
    histories = {
        initialization: _load_history(
            run_root / "models" / task / initialization / f"seed_{seed}" / "history.json"
        )
        for initialization in INITIALIZATIONS
    }
    summary = summarize_histories(histories)
    summary.update({"task": task, "seed": seed})

    metrics_dir = run_root / "metrics" / "convergence" / f"seed_{seed}"
    figure_dir = run_root / "figures" / "convergence" / f"seed_{seed}"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    csv_path = metrics_dir / f"{task}_epoch_losses.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("initialization", "epoch", "train_mse", "validation_relative_l2"),
        )
        writer.writeheader()
        for initialization in INITIALIZATIONS:
            for row in histories[initialization]:
                writer.writerow({"initialization": initialization, **row})

    summary_path = metrics_dir / f"{task}_convergence_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    colors = {"pretrained": "#C44E52", "scratch": "#3B7A8F"}
    labels = {"pretrained": "GeoPT pretrained", "scratch": "From scratch"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for initialization in INITIALIZATIONS:
        rows = histories[initialization]
        epoch = np.asarray([row["epoch"] for row in rows])
        train = np.asarray([row["train_mse"] for row in rows], dtype=float)
        validation = np.asarray([row["validation_relative_l2"] for row in rows], dtype=float)
        color = colors[initialization]
        axes[0].plot(epoch, train, color=color, alpha=0.18, linewidth=0.8)
        axes[0].plot(epoch, _moving_average(train), color=color, linewidth=2.0,
                     label=labels[initialization])
        axes[1].plot(epoch, validation, color=color, alpha=0.18, linewidth=0.8)
        axes[1].plot(epoch, _moving_average(validation), color=color, linewidth=2.0,
                     label=labels[initialization])
        best = summary["runs"][initialization]
        axes[1].scatter(
            best["best_epoch"], best["best_validation_relative_l2"],
            color=color, edgecolor="white", linewidth=0.8, s=48, zorder=4,
        )

    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Normalized MSE")
    axes[0].set_yscale("log")
    axes[1].set(title="Validation error", xlabel="Epoch", ylabel="Relative L2")
    axes[1].axhline(0.30, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    pre_epoch = summary["runs"]["pretrained"]["epochs_to_threshold"]["0.30"]
    scratch_epoch = summary["runs"]["scratch"]["epochs_to_threshold"]["0.30"]
    axes[1].text(
        0.98, 0.97, f"First <= 0.30\nGeoPT: {pre_epoch} epochs\nScratch: {scratch_epoch} epochs",
        transform=axes[1].transAxes, ha="right", va="top", fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )
    for axis in axes:
        axis.grid(True, color="#DDDDDD", linewidth=0.7)
        axis.legend(frameon=False)
        axis.set_xlim(1, max(len(rows) for rows in histories.values()))
    figure.suptitle(f"GeoPT transfer vs from-scratch convergence (seed {seed})")
    png_path = figure_dir / f"{task}_loss_convergence.png"
    pdf_path = figure_dir / f"{task}_loss_convergence.pdf"
    figure.savefig(png_path, dpi=220)
    figure.savefig(pdf_path)
    plt.close(figure)

    return {
        "epoch_losses_csv": str(csv_path),
        "summary_json": str(summary_path),
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "summary": summary,
    }
