#!/usr/bin/env python3
"""Plot Stage A pilot balanced train loss and clear multi-horizon validation curves."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
PILOT_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_full_training_multistage_v1/pilot"
)
OUTPUT = ROOT / "docs/figures/h1_16wind_multistage_pilot_20260817"
MODELS = {
    "dynamic_geopt": ("DynamicTransolver + GeoPT", "#D55E00"),
    "dynamic_scratch": ("DynamicTransolver scratch", "#CC79A7"),
}
FONT_CANDIDATES = (
    ROOT / "docs/assets/fonts/NotoSansCJKsc-Regular.otf",
    Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/docs/assets/fonts/NotoSansCJKsc-Regular.otf"),
)


def configure_font() -> None:
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("NotoSansCJKsc-Regular.otf was not found")
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})


def read_run(model: str) -> tuple[list[dict], dict]:
    directory = PILOT_ROOT / model / "seed_17"
    with (directory / "update_history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    return rows, summary


def binned_median(updates: np.ndarray, values: np.ndarray, width: int = 100) -> tuple[np.ndarray, np.ndarray]:
    centers, medians = [], []
    for start in range(1, int(updates.max()) + 1, width):
        stop = start + width
        mask = (updates >= start) & (updates < stop)
        if np.any(mask):
            centers.append((start + stop - 1) / 2.0)
            medians.append(float(np.median(values[mask])))
    return np.asarray(centers), np.asarray(medians)


def horizon_values(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    updates, values = [], []
    for row in rows:
        if row[key] in ("", "None"):
            continue
        updates.append(int(row["optimizer_update"]))
        values.append(float(row[key]))
    return np.asarray(updates), np.asarray(values)


def style(axis: plt.Axes) -> None:
    axis.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
    axis.spines[["top", "right"]].set_visible(False)


def trajectory_key(trajectory_id: str) -> tuple[int, int]:
    pieces = trajectory_id.split("_")
    speed = int(pieces[1][1:])
    yaw_text = pieces[-1]
    yaw = -int(yaw_text[1:]) if yaw_text.startswith("m") else int(yaw_text[1:])
    return speed, yaw


def trajectory_title(trajectory_id: str) -> str:
    speed, yaw = trajectory_key(trajectory_id)
    return f"来流 {speed} m/s，偏航 {yaw:+d}°"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configure_font()

    histories = {model: read_run(model)[0] for model in MODELS}
    summaries = {model: read_run(model)[1] for model in MODELS}

    # Figure 1: overall balanced loss + three separate validation horizons.
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), constrained_layout=True)
    for model, (label, color) in MODELS.items():
        rows = histories[model]
        updates = np.asarray([int(row["optimizer_update"]) for row in rows])
        balanced = np.asarray([float(row["train_loss_balanced"]) for row in rows])
        centers, medians = binned_median(updates, balanced)
        axes[0][0].plot(centers, medians, color=color, linewidth=2.0, label=label)
    axes[0][0].set_title("总体 normalized (balanced) train loss", fontweight="bold")
    axes[0][0].set_xlabel("optimizer update")
    axes[0][0].set_ylabel("balanced MSE（log）")
    axes[0][0].set_yscale("log")
    axes[0][0].legend(frameon=False, fontsize=9)
    style(axes[0][0])

    for axis, horizon_key, title in (
        (axes[0][1], "validation_25_relative_l2", "验证 25 步 relative L2"),
        (axes[1][0], "validation_100_relative_l2", "验证 100 步 relative L2"),
        (axes[1][1], "validation_199_relative_l2", "验证 199 步 relative L2"),
    ):
        for model, (label, color) in MODELS.items():
            x, y = horizon_values(histories[model], horizon_key)
            axis.plot(x, y, color=color, linewidth=2.0, label=label)
            if horizon_key == "validation_199_relative_l2":
                best_update = int(summaries[model]["best_update"])
                index = int(np.flatnonzero(x == best_update)[0])
                axis.scatter(
                    best_update, y[index], color=color, edgecolor="white",
                    linewidth=0.8, s=60, zorder=6,
                )
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel("optimizer update")
        axis.set_ylabel("relative L2")
        axis.legend(frameon=False, fontsize=8.5)
        style(axis)

    figure.suptitle(
        "Stage A pilot：seed 17，仅 normalized loss\n199 步面板中的实心圆为 best checkpoint",
        fontsize=14, fontweight="bold",
    )
    figure.savefig(OUTPUT / "stage_a_pilot_loss_curves_zh.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_pilot_loss_curves_zh.pdf", bbox_inches="tight")
    plt.close(figure)

    # Figure 2: per-wind normalized (balanced) train loss.
    trajectory_ids = sorted(
        {row["trajectory_id"] for rows in histories.values() for row in rows},
        key=trajectory_key,
    )
    wind_figure, wind_axes = plt.subplots(5, 2, figsize=(15.5, 19.5), sharex=True, sharey=True)
    wind_figure.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.06, hspace=0.30, wspace=0.12)
    for axis, trajectory_id in zip(wind_axes.flat, trajectory_ids):
        for model, (label, color) in MODELS.items():
            wind_rows = [row for row in histories[model] if row["trajectory_id"] == trajectory_id]
            updates = np.asarray([int(row["optimizer_update"]) for row in wind_rows])
            balanced = np.asarray([float(row["train_loss_balanced"]) for row in wind_rows])
            centers, medians = binned_median(updates, balanced)
            axis.plot(centers, medians, color=color, linewidth=2.0, label=label)
        axis.set_title(trajectory_title(trajectory_id), fontsize=10.5, fontweight="bold")
        axis.set_yscale("log")
        style(axis)
    for axis in wind_axes[-1]:
        axis.set_xlabel("optimizer update")
    for axis in wind_axes[:, 0]:
        axis.set_ylabel("balanced MSE（log）")
    wind_figure.legend(
        handles=[
            plt.Line2D([], [], color=MODELS[model][1], linewidth=2.0, label=MODELS[model][0])
            for model in MODELS
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        frameon=False,
    )
    wind_figure.suptitle(
        "Stage A pilot：逐风况 normalized (balanced) train loss\n曲线为每 100 updates 分箱中位数",
        fontsize=14, fontweight="bold", y=0.985,
    )
    wind_figure.savefig(
        OUTPUT / "stage_a_pilot_train_loss_by_wind_zh.png",
        dpi=220, bbox_inches="tight",
    )
    wind_figure.savefig(
        OUTPUT / "stage_a_pilot_train_loss_by_wind_zh.pdf",
        bbox_inches="tight",
    )
    plt.close(wind_figure)

    print(json.dumps({
        "loss_curves": str(OUTPUT / "stage_a_pilot_loss_curves_zh.png"),
        "by_wind": str(OUTPUT / "stage_a_pilot_train_loss_by_wind_zh.png"),
    }, indent=2))


if __name__ == "__main__":
    main()
