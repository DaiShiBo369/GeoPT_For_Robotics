#!/usr/bin/env python3
"""Render the formal Stage A 3000-update results (4 models x 3 seeds, 12 runs)."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
RUN_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_stage_a_12000_all_v1/runs"
)
OUTPUT = ROOT / "docs/figures/h1_16wind_stage_a_12000update_20260819"
SEEDS = (17,)
MODE = os.environ.get("MODE", "balanced")
MODELS = {
    f"{MODE}_dynamic_geopt": ("DynamicTransolver+GeoPT", "#D55E00"),
    f"{MODE}_dynamic_scratch": ("DynamicTransolver scratch", "#CC79A7"),
    f"{MODE}_mgn_knn": ("MGN-kNN", "#0072B2"),
    f"{MODE}_sdf_gns": ("SDF-GNS", "#009E73"),
}
HORIZONS = (
    ("validation_25_relative_l2", "25 步"),
    ("validation_50_relative_l2", "50 步"),
    ("validation_100_relative_l2", "100 步"),
    ("validation_199_relative_l2", "199 步"),
)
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


def load_run(model: str, seed: int) -> tuple[list[dict], dict]:
    directory = RUN_ROOT / model / f"seed_{seed}"
    with (directory / "update_history.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    return rows, summary


def horizon_values(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    updates, values = [], []
    for row in rows:
        if row[key] not in ("", "None"):
            updates.append(int(row["optimizer_update"]))
            values.append(float(row[key]))
    return np.asarray(updates), np.asarray(values)


def binned_median(updates: np.ndarray, values: np.ndarray, width: int = 100) -> tuple[np.ndarray, np.ndarray]:
    centers, medians = [], []
    for start in range(1, int(updates.max()) + 1, width):
        stop = start + width
        mask = (updates >= start) & (updates < stop)
        if np.any(mask):
            centers.append((start + stop - 1) / 2.0)
            medians.append(float(np.median(values[mask])))
    return np.asarray(centers), np.asarray(medians)


def median_curve_across_seeds(
    histories: dict, model: str, seeds: tuple[int, ...], key: str
) -> tuple[np.ndarray, np.ndarray]:
    per_seed = [horizon_values(histories[(model, seed)], key) for seed in seeds]
    if not per_seed or not per_seed[0][0].size:
        return np.asarray([]), np.asarray([])
    updates = per_seed[0][0]
    values = np.stack([values for _updates, values in per_seed])
    return updates, np.median(values, axis=0)


def collect_metrics() -> dict:
    per_seed: dict[tuple[str, int], dict] = {}
    for model in MODELS:
        for seed in SEEDS:
            rows, summary = load_run(model, seed)
            metrics = {
                "model": model,
                "model_label": MODELS[model][0],
                "seed": seed,
                "status": summary.get("status"),
                "updates_completed": summary.get("updates_completed"),
                "best_update": summary.get("best_update"),
                "best_validation_199_relative_l2": summary.get("best_validation_199_relative_l2"),
                "first_pass_coverage_complete": summary.get("first_pass_coverage_complete"),
                "first_pass_unique_samples": summary.get("first_pass_unique_samples"),
                "final_probe_raw_mse_mean": summary["final_train_probe"]["raw_mse_mean"],
                "final_probe_balanced_mse_mean": summary["final_train_probe"]["balanced_mse_mean"],
                "final_probe_raw_over_persistence_mean": summary["final_train_probe"]["raw_over_persistence_mean"],
                "cumulative_seconds": float(rows[-1]["cumulative_seconds"]),
                "peak_cuda_memory_allocated_mb": float(rows[-1]["peak_cuda_memory_allocated_mb"]),
            }
            for key, _label in HORIZONS:
                x, y = horizon_values(rows, key)
                metrics[f"best_{key}"] = float(y.min()) if y.size else None
            metrics["final_probe_per_wind"] = summary["final_train_probe"]["per_wind"]
            per_seed[(model, seed)] = metrics
    return per_seed


def save_metrics(per_seed: dict) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for key, metrics in per_seed.items():
        rows_out.append({k: v for k, v in metrics.items() if k != "final_probe_per_wind"})
    with (OUTPUT / "stage_a_12000update_per_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    aggregate = []
    for model in MODELS:
        group = [per_seed[(model, seed)] for seed in SEEDS]
        row = {"model": model, "model_label": MODELS[model][0], "n": 3}
        for key, _label in HORIZONS:
            values = [m[f"best_{key}"] for m in group]
            row[f"best_{key}_mean"] = float(np.mean(values))
            row[f"best_{key}_std"] = float(np.std(values, ddof=0))
        row["best_validation_199_relative_l2_mean"] = float(
            np.mean([m["best_validation_199_relative_l2"] for m in group])
        )
        row["best_validation_199_relative_l2_std"] = float(
            np.std([m["best_validation_199_relative_l2"] for m in group], ddof=0)
        )
        for metric in ("final_probe_raw_mse_mean", "final_probe_balanced_mse_mean", "final_probe_raw_over_persistence_mean"):
            values = [m[metric] for m in group]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=0))
        aggregate.append(row)
    with (OUTPUT / "stage_a_12000update_aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate)
    return aggregate


def figure_loss_curves(histories: dict, summaries: dict, with_persistence: bool = False) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15.0, 9.6), constrained_layout=True)

    for model, (label, color) in MODELS.items():
        all_points = []
        for seed in SEEDS:
            rows = histories[(model, seed)]
            updates = np.asarray([int(row["optimizer_update"]) for row in rows])
            if with_persistence:
                values = np.asarray([float(row["train_loss_raw"]) for row in rows])
            else:
                key = "train_loss_raw" if MODE == "raw" else "train_loss_balanced"
                values = np.asarray([float(row[key]) for row in rows])
            all_points.append((updates, values))
            axes[0][0].plot(updates, values, color=color, linewidth=0.65, alpha=0.30)
        centers, medians = binned_median(
            np.concatenate([p[0] for p in all_points]),
            np.concatenate([p[1] for p in all_points]),
        )
        axes[0][0].plot(centers, medians, color=color, linewidth=2.2, label=label)
    if with_persistence:
        persistence_points = []
        for seed in SEEDS:
            rows = histories[("dynamic_geopt", seed)]
            updates = np.asarray([int(row["optimizer_update"]) for row in rows])
            persistence = np.asarray([float(row["train_persistence_loss"]) for row in rows])
            persistence_points.append((updates, persistence))
        p_centers, p_medians = binned_median(
            np.concatenate([p[0] for p in persistence_points]),
            np.concatenate([p[1] for p in persistence_points]),
        )
        axes[0][0].plot(
            p_centers, p_medians, color="#42484F", linestyle="--", linewidth=2.0,
            label="persistence（第一帧作为后续输出）",
        )
        axes[0][0].set_title("train loss：模型 raw MSE vs persistence（每 update）", fontweight="bold")
        axes[0][0].set_ylabel("MSE（log）")
    else:
        axes[0][0].set_title(f"{MODE} train loss（每 update）", fontweight="bold")
        axes[0][0].set_ylabel(f"{MODE} MSE（log）")
    axes[0][0].set_xlabel("optimizer update")
    axes[0][0].set_yscale("log")
    axes[0][0].legend(frameon=False, fontsize=8.5, ncol=2)
    style(axes[0][0])

    for axis, (key, label) in zip(
        (axes[0][1], axes[1][0], axes[1][1]),
        HORIZONS[0:1] + HORIZONS[2:4],
    ):
        if with_persistence:
            axis.axhline(
                1.0, color="#333333", linestyle="--", linewidth=1.5,
                label="persistence（第一帧作为后续输出，relative L2 = 1.0）",
            )
        for model, (model_label, color) in MODELS.items():
            for seed in SEEDS:
                x, y = horizon_values(histories[(model, seed)], key)
                axis.plot(x, y, color=color, linewidth=0.9, alpha=0.35)
                if key == "validation_199_relative_l2":
                    best_update = int(summaries[(model, seed)]["best_update"])
                    index = int(np.flatnonzero(x == best_update)[0])
                    axis.scatter(
                        best_update, y[index], color=color, edgecolor="white",
                        linewidth=0.7, s=42, zorder=6,
                    )
            x, y = median_curve_across_seeds(histories, model, SEEDS, key)
            if x.size:
                axis.plot(x, y, color=color, linewidth=2.1, label=model_label)
        axis.set_title(f"验证 {label} relative L2", fontweight="bold")
        axis.set_xlabel("optimizer update")
        axis.set_ylabel("relative L2")
        axis.legend(frameon=False, fontsize=8.5, ncol=2)
        style(axis)

    suffix = "_with_persistence" if with_persistence else ""
    title_note = (
        "训练面板深色虚线为 persistence loss（把输入帧作为后续输出的 MSE）；"
        "验证面板虚线为 persistence 基线（relative L2 = 1.0），曲线低于虚线表示优于 persistence。"
        if with_persistence
        else "浅色细线为各 seed，深色粗线为三种子均值；199 步面板实心圆为各 run best checkpoint。"
    )
    figure.suptitle(
        "Stage A（12000 updates，250k 点）：四模型 × 单 seed 训练/验证曲线\n"
        + title_note,
        fontsize=13.5, fontweight="bold",
    )
    figure.savefig(OUTPUT / f"stage_a_12000update_loss_curves{suffix}_zh.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / f"stage_a_12000update_loss_curves{suffix}_zh.pdf", bbox_inches="tight")
    plt.close(figure)


def figure_aggregate_validation(per_seed: dict, aggregate: list[dict]) -> None:
    figure, axis = plt.subplots(figsize=(11.0, 5.6), constrained_layout=True)
    keys = [(f"best_{key}", label) for key, label in HORIZONS]
    x = np.arange(len(MODELS))
    width = 0.20
    for offset, (key, label) in enumerate(keys):
        means = [row[f"{key}_mean"] for row in aggregate]
        stds = [row[f"{key}_std"] for row in aggregate]
        bars = axis.bar(x + (offset - 1.5) * width, means, width * 0.92,
                        yerr=stds, capsize=2.5, label=label,
                        color=plt.cm.viridis(0.15 + 0.22 * offset))
        for model_index, model in enumerate(MODELS):
            for seed in SEEDS:
                axis.scatter(
                    x[model_index] + (offset - 1.5) * width,
                    per_seed[(model, seed)][key],
                    s=16, color="black", alpha=0.55, zorder=5,
                )
    axis.set_xticks(x)
    axis.set_xticklabels([MODELS[model][0] for model in MODELS], fontsize=10)
    axis.set_ylabel("best relative L2（按对应 horizon）")
    axis.set_title(
        "Stage A 12000 updates：各模型 best validation relative L2（单 seed）",
        fontweight="bold",
    )
    axis.legend(frameon=False, ncol=4, fontsize=9)
    style(axis)
    figure.savefig(OUTPUT / "stage_a_12000update_aggregate_validation_zh.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_12000update_aggregate_validation_zh.pdf", bbox_inches="tight")
    plt.close(figure)


def figure_per_seed_validation_199(per_seed: dict) -> None:
    figure, axis = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    x = np.arange(len(SEEDS))
    width = 0.20
    for model_index, model in enumerate(MODELS):
        values = [per_seed[(model, seed)]["best_validation_199_relative_l2"] for seed in SEEDS]
        axis.bar(x + (model_index - 1.5) * width, values, width * 0.92,
                 label=MODELS[model][0], color=MODELS[model][1])
    axis.set_xticks(x)
    axis.set_xticklabels([f"seed {seed}" for seed in SEEDS])
    axis.set_ylabel("best validation 199-step relative L2")
    axis.set_title("Stage A 12000 updates：分 seed best 199 步验证 relative L2", fontweight="bold")
    axis.legend(frameon=False, ncol=2, fontsize=9)
    style(axis)
    figure.savefig(OUTPUT / "stage_a_12000update_per_seed_validation_199_zh.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_12000update_per_seed_validation_199_zh.pdf", bbox_inches="tight")
    plt.close(figure)


def figure_final_probe(per_seed: dict) -> None:
    trajectories = sorted(
        per_seed[(f"{MODE}_dynamic_geopt", 17)]["final_probe_per_wind"].keys(),
        key=trajectory_key,
    )
    figure, axes = plt.subplots(1, 2, figsize=(15.0, 6.2), constrained_layout=True)
    for axis, (metric, title, fmt) in zip(
        axes,
        (
            ("balanced_mse_mean", "final probe balanced MSE", "0.0120"),
            ("raw_over_persistence_mean", "final probe MSE / persistence", "0.90"),
        ),
    ):
        matrix = np.zeros((len(trajectories), len(MODELS)))
        for row, trajectory_id in enumerate(trajectories):
            for column, model in enumerate(MODELS):
                values = [
                    per_seed[(model, seed)]["final_probe_per_wind"][trajectory_id][metric]
                    for seed in SEEDS
                ]
                matrix[row, column] = float(np.mean(values))
        image = axis.imshow(matrix, cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(MODELS)))
        axis.set_xticklabels([MODELS[model][0] for model in MODELS], rotation=20, ha="right", fontsize=9)
        axis.set_yticks(range(len(trajectories)))
        axis.set_yticklabels([trajectory_title(t) for t in trajectories], fontsize=9)
        for row in range(len(trajectories)):
            for column in range(len(MODELS)):
                axis.text(column, row, f"{matrix[row, column]:.4f}" if "ratio" not in metric else f"{matrix[row, column]:.3f}",
                          ha="center", va="center", color="white", fontsize=7.5)
        axis.set_title(title, fontweight="bold")
        figure.colorbar(image, ax=axis, fraction=0.045, pad=0.03)
        style(axis)
    figure.suptitle(
        "Stage A 12000 updates：固定 20-probe 最终 one-step 评估（单 seed）",
        fontsize=13.5, fontweight="bold",
    )
    figure.savefig(OUTPUT / "stage_a_12000update_final_probe_zh.png", dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_12000update_final_probe_zh.pdf", bbox_inches="tight")
    plt.close(figure)


def figure_train_loss_by_wind(histories: dict) -> None:
    trajectories = sorted(
        {row["trajectory_id"] for rows in histories.values() for row in rows},
        key=trajectory_key,
    )
    wind_figure, wind_axes = plt.subplots(5, 2, figsize=(15.5, 19.5), sharex=True, sharey=True)
    wind_figure.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.055, hspace=0.32, wspace=0.12)
    for axis, trajectory_id in zip(wind_axes.flat, trajectories):
        for model, (label, color) in MODELS.items():
            points = []
            for seed in SEEDS:
                wind_rows = [row for row in histories[(model, seed)] if row["trajectory_id"] == trajectory_id]
                updates = np.asarray([int(row["optimizer_update"]) for row in wind_rows])
                balanced = np.asarray([float(row["train_loss_balanced"]) for row in wind_rows])
                points.append((updates, balanced))
            all_updates = np.concatenate([p[0] for p in points])
            all_values = np.concatenate([p[1] for p in points])
            centers, medians = binned_median(all_updates, all_values)
            axis.plot(centers, medians, color=color, linewidth=1.8, label=label)
        axis.set_title(trajectory_title(trajectory_id), fontsize=10)
        axis.set_yscale("log")
        style(axis)
        if axis in (wind_axes[0, 0],):
            axis.legend(frameon=False, fontsize=8)
    wind_figure.suptitle(
        "Stage A 12000 updates：十条训练风况 balanced train loss（单 seed 分箱中位数）",
        fontsize=14, fontweight="bold",
    )
    wind_figure.savefig(OUTPUT / "stage_a_12000update_train_loss_by_wind_zh.png", dpi=180, bbox_inches="tight")
    wind_figure.savefig(OUTPUT / "stage_a_12000update_train_loss_by_wind_zh.pdf", bbox_inches="tight")
    plt.close(wind_figure)


def write_manifest() -> None:
    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_root": str(RUN_ROOT),
        "models": {model: label for model, (label, _color) in MODELS.items()},
        "seeds": list(SEEDS),
        "total_updates": 12000,
        "points": 250000,
        "figures": sorted(path.name for path in OUTPUT.glob("*.png")),
        "caveats": [
            "12000-update 实验当前只跑 seed 17，单 seed 不计算统计标准差。",
            "balanced/raw 分别为不同输入口径，不做混合平均。",
            "checkpoint 以 validation 199-step relative L2 为主排序指标。",
        ],
    }
    (OUTPUT / "stage_a_12000update_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configure_font()
    per_seed = collect_metrics()
    aggregate = save_metrics(per_seed)
    histories = {(model, seed): load_run(model, seed)[0] for model in MODELS for seed in SEEDS}
    summaries = {(model, seed): load_run(model, seed)[1] for model in MODELS for seed in SEEDS}
    figure_loss_curves(histories, summaries)
    figure_loss_curves(histories, summaries, with_persistence=True)
    figure_aggregate_validation(per_seed, aggregate)
    figure_per_seed_validation_199(per_seed)
    figure_final_probe(per_seed)
    figure_train_loss_by_wind(histories)
    write_manifest()
    print("figures written to", OUTPUT)


if __name__ == "__main__":
    main()
