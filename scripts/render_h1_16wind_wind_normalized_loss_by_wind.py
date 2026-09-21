#!/usr/bin/env python3
"""Trace every sampled training transition and plot raw/balanced loss by training wind."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/figures/h1_16wind_normloss_results_20260817"
RUN_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_fullpoint_1500update_wind_normalized_loss_v1"
)
MODELS = {
    "dynamic_geopt": ("DynamicTransolver + GeoPT 预训练", "#D55E00", "o"),
    "dynamic_scratch": ("DynamicTransolver 随机初始化", "#CC79A7", "s"),
    "mgn_knn": ("MGN-kNN", "#0072B2", "^"),
    "sdf_gns": ("SDF-GNS", "#009E73", "D"),
}
SEEDS = (17, 29, 43)
FONT_CANDIDATES = (
    ROOT / "docs/assets/fonts/NotoSansCJKsc-Regular.otf",
    Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/docs/assets/fonts/NotoSansCJKsc-Regular.otf"),
)


def configure_style() -> None:
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("NotoSansCJKsc-Regular.otf was not found")
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def trajectory_key(trajectory_id: str) -> tuple[int, int]:
    pieces = trajectory_id.split("_")
    speed = int(pieces[1][1:])
    yaw_text = pieces[-1]
    yaw = -int(yaw_text[1:]) if yaw_text.startswith("m") else int(yaw_text[1:])
    return speed, yaw


def trajectory_title(trajectory_id: str) -> str:
    speed, yaw = trajectory_key(trajectory_id)
    return f"来流 {speed} m/s，偏航 {yaw:+d}°"


def load_traces() -> list[dict]:
    traces = []
    for model in MODELS:
        for seed in SEEDS:
            path = RUN_ROOT / "runs" / model / f"seed_{seed}" / "epoch_history.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != 1500:
                raise ValueError(f"expected 1500 rows in {path}, got {len(rows)}")
            for row in rows:
                traces.append({
                    "model": model,
                    "seed": seed,
                    "epoch": int(row["epoch"]),
                    "trajectory_id": row["train_trajectory_id"],
                    "input_frame_index": int(row["train_time_index"]),
                    "target_frame_index": int(row["train_time_index"]) + 1,
                    "sample_index": int(row["train_sample_index"]),
                    "train_mse_raw": float(row["train_loss_raw"]),
                    "train_mse_balanced": float(row["train_loss_balanced"]),
                    "persistence_mse": float(row["train_persistence_loss"]),
                    "wind_scale": float(row["train_wind_loss_scale"]),
                    "wind_weight": float(row["train_wind_loss_weight"]),
                })
    return traces


def validate_traces(traces: list[dict]) -> list[str]:
    if len(traces) != 1500 * len(MODELS) * len(SEEDS):
        raise ValueError(f"expected 18000 trace rows, got {len(traces)}")
    trajectories = sorted({row["trajectory_id"] for row in traces}, key=trajectory_key)
    if len(trajectories) != 10:
        raise ValueError(f"expected 10 training winds, got {trajectories}")
    schedule = defaultdict(set)
    for row in traces:
        schedule[(row["seed"], row["epoch"])].add(
            (row["trajectory_id"], row["input_frame_index"], row["sample_index"])
        )
    mismatches = [key for key, values in schedule.items() if len(values) != 1]
    if mismatches:
        raise ValueError(f"model sampling mismatch at {mismatches[:5]}")
    return trajectories


def write_trace_csv(traces: list[dict]) -> None:
    fields = (
        "model", "seed", "epoch", "trajectory_id", "input_frame_index",
        "target_frame_index", "sample_index", "train_mse_raw",
        "train_mse_balanced", "persistence_mse", "wind_scale", "wind_weight",
    )
    with (OUTPUT / "wind_normalized_loss_epoch_trace.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(traces)


def write_summary_csv(traces: list[dict]) -> None:
    groups = defaultdict(list)
    for row in traces:
        groups[(row["model"], row["trajectory_id"])].append(row)
    fields = (
        "model", "trajectory_id", "samples", "unique_input_frames",
        "train_mse_raw_mean", "train_mse_raw_median", "train_mse_raw_p10",
        "train_mse_raw_p90", "train_mse_balanced_mean",
        "train_mse_balanced_median", "raw_over_persistence_mean",
    )
    with (OUTPUT / "wind_normalized_loss_by_wind_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(groups, key=lambda item: (trajectory_key(item[1]), item[0])):
            rows = groups[key]
            raw = np.asarray([row["train_mse_raw"] for row in rows], dtype=np.float64)
            balanced = np.asarray(
                [row["train_mse_balanced"] for row in rows], dtype=np.float64
            )
            persistence = np.asarray(
                [row["persistence_mse"] for row in rows], dtype=np.float64
            )
            writer.writerow({
                "model": key[0],
                "trajectory_id": key[1],
                "samples": len(rows),
                "unique_input_frames": len({row["input_frame_index"] for row in rows}),
                "train_mse_raw_mean": float(raw.mean()),
                "train_mse_raw_median": float(np.median(raw)),
                "train_mse_raw_p10": float(np.quantile(raw, 0.10)),
                "train_mse_raw_p90": float(np.quantile(raw, 0.90)),
                "train_mse_balanced_mean": float(balanced.mean()),
                "train_mse_balanced_median": float(np.median(balanced)),
                "raw_over_persistence_mean": float(np.mean(raw / persistence)),
            })


def binned_median(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    width = 100
    centers, medians = [], []
    for start in range(1, 1501, width):
        stop = min(start + width, 1501)
        values = [row[key] for row in rows if start <= row["epoch"] < stop]
        if values:
            centers.append((start + stop - 1) / 2.0)
            medians.append(float(np.median(values)))
    return np.asarray(centers), np.asarray(medians)


def make_figure(traces: list[dict], trajectories: list[str]) -> None:
    figure, axes = plt.subplots(5, 2, figsize=(15.5, 20.5), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.90, top=0.925, bottom=0.095, hspace=0.29, wspace=0.14)
    frame_norm = colors.Normalize(vmin=0, vmax=198)
    frame_map = plt.get_cmap("viridis")
    for axis, trajectory_id in zip(axes.flat, trajectories):
        wind_rows = [row for row in traces if row["trajectory_id"] == trajectory_id]
        for model, (_, line_color, marker) in MODELS.items():
            model_rows = [row for row in wind_rows if row["model"] == model]
            axis.scatter(
                [row["epoch"] for row in model_rows],
                [row["train_mse_raw"] for row in model_rows],
                c=[row["input_frame_index"] for row in model_rows],
                cmap=frame_map,
                norm=frame_norm,
                marker=marker,
                s=9,
                alpha=0.16,
                edgecolors="none",
                rasterized=True,
            )
            epochs, raw_medians = binned_median(model_rows, "train_mse_raw")
            _, balanced_medians = binned_median(model_rows, "train_mse_balanced")
            axis.plot(epochs, raw_medians, color=line_color, linewidth=2.1)
            axis.plot(
                epochs, balanced_medians, color=line_color, linewidth=1.7,
                linestyle="--", alpha=0.85,
            )
        axis.set_title(trajectory_title(trajectory_id), fontsize=11.5, fontweight="bold")
        axis.set_yscale("log")
        axis.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
    for axis in axes[-1]:
        axis.set_xlabel("训练轮次（epoch）", fontsize=10)
    for axis in axes[:, 0]:
        axis.set_ylabel("该次抽样 transition 的训练 MSE", fontsize=10)

    legend_handles = [
        Line2D(
            [], [], color=color, marker=marker, markerfacecolor="#808080",
            markeredgecolor="none", linewidth=2.1, markersize=5, label=label,
        )
        for label, color, marker in MODELS.values()
    ]
    legend_handles += [
        Line2D([], [], color="#42484F", linewidth=2.1, label="raw 分箱中位"),
        Line2D([], [], color="#42484F", linewidth=1.7, linestyle="--", label="balanced 分箱中位"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.038),
        ncol=6,
        frameon=False,
        fontsize=9.2,
    )
    scalar = plt.cm.ScalarMappable(norm=frame_norm, cmap=frame_map)
    colorbar_axis = figure.add_axes((0.925, 0.18, 0.015, 0.62))
    colorbar = figure.colorbar(scalar, cax=colorbar_axis)
    colorbar.set_label("被抽中的输入帧索引 t（监督目标为 t+1）", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    figure.suptitle(
        "H1 十条训练风况逐 epoch：风况归一化 loss，1500 次全点数更新\n"
        "散点为实际抽中 transition 的 raw MSE（颜色为帧索引）；实线为 raw、虚线为 balanced 的每 100 updates 中位",
        fontsize=15, fontweight="bold", y=0.975,
    )
    output = OUTPUT / "1500_update_wind_normalized_loss_by_wind_zh"
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    traces = load_traces()
    trajectory_order = validate_traces(traces)
    write_trace_csv(traces)
    write_summary_csv(traces)
    make_figure(traces, trajectory_order)
    manifest = {
        "generated_by": str(Path(__file__).resolve()),
        "source_root": str(RUN_ROOT),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "training_winds": trajectory_order,
        "sampling_contract": "same seed and epoch select the same transition across all four models",
        "scatter_color": "input frame index t; supervised target is frame t+1",
        "trend": "median across all three seeds within 100-update bins",
        "solid_line": "train_mse_raw",
        "dashed_line": "train_mse_balanced",
        "outputs": [
            str(OUTPUT / "1500_update_wind_normalized_loss_by_wind_zh.png"),
            str(OUTPUT / "1500_update_wind_normalized_loss_by_wind_zh.pdf"),
        ],
    }
    (OUTPUT / "wind_normalized_loss_by_wind_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
