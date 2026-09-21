#!/usr/bin/env python3
"""Trace every sampled training transition and plot MSE by training wind."""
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
OUTPUT = ROOT / "docs/figures/h1_16wind_train_loss_by_wind_20260816"
RUN_ROOTS = {
    500: Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_500update_full_v1"),
    1500: Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1"),
}
MODELS = {
    "dynamic_geopt": ("DynamicTransolver + GeoPT 预训练", "#D55E00", "o"),
    "dynamic_scratch": ("DynamicTransolver 随机初始化", "#CC79A7", "s"),
    "mgn_knn": ("MGN-kNN", "#0072B2", "^"),
    "sdf_gns": ("SDF-GNS", "#009E73", "D"),
}
SEEDS = (17, 29, 43)
TRACE_FIELDS = (
    "budget",
    "model",
    "seed",
    "epoch",
    "trajectory_id",
    "input_frame_index",
    "target_frame_index",
    "sample_index",
    "train_mse",
    "persistence_mse",
)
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


def load_traces() -> list[dict]:
    traces = []
    for budget, root in RUN_ROOTS.items():
        for model in MODELS:
            for seed in SEEDS:
                path = root / "runs" / model / f"seed_{seed}" / "epoch_history.csv"
                with path.open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                if len(rows) != budget:
                    raise ValueError(f"expected {budget} rows in {path}, got {len(rows)}")
                for row in rows:
                    input_frame = int(row["train_time_index"])
                    traces.append({
                        "budget": budget,
                        "model": model,
                        "seed": seed,
                        "epoch": int(row["epoch"]),
                        "trajectory_id": row["train_trajectory_id"],
                        "input_frame_index": input_frame,
                        "target_frame_index": input_frame + 1,
                        "sample_index": int(row["train_sample_index"]),
                        "train_mse": float(row["train_loss"]),
                        "persistence_mse": float(row["train_persistence_loss"]),
                    })
    return traces


def validate_traces(traces: list[dict]) -> dict[int, list[str]]:
    trajectory_order = {}
    for budget in RUN_ROOTS:
        selected = [row for row in traces if row["budget"] == budget]
        expected = budget * len(MODELS) * len(SEEDS)
        if len(selected) != expected:
            raise ValueError(f"budget {budget}: expected {expected} traces, got {len(selected)}")
        trajectories = sorted({row["trajectory_id"] for row in selected}, key=trajectory_key)
        if len(trajectories) != 10:
            raise ValueError(f"budget {budget}: expected 10 training winds, got {trajectories}")
        trajectory_order[budget] = trajectories

        schedule = defaultdict(set)
        for row in selected:
            schedule[(row["seed"], row["epoch"])].add((
                row["trajectory_id"], row["input_frame_index"], row["sample_index"],
            ))
        mismatches = [key for key, values in schedule.items() if len(values) != 1]
        if mismatches:
            raise ValueError(f"budget {budget}: model sampling mismatch at {mismatches[:5]}")
    return trajectory_order


def trajectory_key(trajectory_id: str) -> tuple[int, int]:
    pieces = trajectory_id.split("_")
    speed = int(pieces[1][1:])
    yaw_text = pieces[-1]
    yaw = -int(yaw_text[1:]) if yaw_text.startswith("m") else int(yaw_text[1:])
    return speed, yaw


def trajectory_title(trajectory_id: str) -> str:
    speed, yaw = trajectory_key(trajectory_id)
    return f"来流 {speed} m/s，偏航 {yaw:+d}°"


def write_trace_csv(traces: list[dict]) -> None:
    with (OUTPUT / "train_loss_epoch_trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACE_FIELDS)
        writer.writeheader()
        writer.writerows(traces)


def write_summary_csv(traces: list[dict]) -> None:
    groups = defaultdict(list)
    frame_sets = defaultdict(set)
    for row in traces:
        key = (row["budget"], row["model"], row["trajectory_id"])
        groups[key].append(row["train_mse"])
        frame_sets[key].add(row["input_frame_index"])
    fields = (
        "budget", "model", "trajectory_id", "samples", "unique_input_frames",
        "train_mse_mean", "train_mse_median", "train_mse_p10", "train_mse_p90",
    )
    with (OUTPUT / "train_loss_by_wind_summary.csv").open(
        "w", newline="", encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in sorted(groups, key=lambda item: (item[0], trajectory_key(item[2]), item[1])):
            values = np.asarray(groups[key], dtype=np.float64)
            writer.writerow({
                "budget": key[0],
                "model": key[1],
                "trajectory_id": key[2],
                "samples": len(values),
                "unique_input_frames": len(frame_sets[key]),
                "train_mse_mean": float(values.mean()),
                "train_mse_median": float(np.median(values)),
                "train_mse_p10": float(np.quantile(values, 0.10)),
                "train_mse_p90": float(np.quantile(values, 0.90)),
            })


def binned_median(rows: list[dict], budget: int) -> tuple[np.ndarray, np.ndarray]:
    width = 50 if budget == 500 else 100
    centers, medians = [], []
    for start in range(1, budget + 1, width):
        stop = min(start + width, budget + 1)
        values = [row["train_mse"] for row in rows if start <= row["epoch"] < stop]
        if values:
            centers.append((start + stop - 1) / 2.0)
            medians.append(float(np.median(values)))
    return np.asarray(centers), np.asarray(medians)


def make_figure(budget: int, traces: list[dict], trajectories: list[str]) -> None:
    selected = [row for row in traces if row["budget"] == budget]
    figure, axes = plt.subplots(5, 2, figsize=(15.5, 20.5), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.90, top=0.925, bottom=0.095, hspace=0.29, wspace=0.14)
    frame_norm = colors.Normalize(vmin=0, vmax=198)
    frame_map = plt.get_cmap("viridis")
    for axis, trajectory_id in zip(axes.flat, trajectories):
        wind_rows = [row for row in selected if row["trajectory_id"] == trajectory_id]
        for model, (_, line_color, marker) in MODELS.items():
            model_rows = [row for row in wind_rows if row["model"] == model]
            axis.scatter(
                [row["epoch"] for row in model_rows],
                [row["train_mse"] for row in model_rows],
                c=[row["input_frame_index"] for row in model_rows],
                cmap=frame_map,
                norm=frame_norm,
                marker=marker,
                s=9,
                alpha=0.18,
                edgecolors="none",
                rasterized=True,
            )
            epochs, medians = binned_median(model_rows, budget)
            axis.plot(epochs, medians, color=line_color, linewidth=2.1)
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
    figure.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.038),
        ncol=4,
        frameon=False,
        fontsize=9.5,
    )
    scalar = plt.cm.ScalarMappable(norm=frame_norm, cmap=frame_map)
    colorbar_axis = figure.add_axes((0.925, 0.18, 0.015, 0.62))
    colorbar = figure.colorbar(scalar, cax=colorbar_axis)
    colorbar.set_label("被抽中的输入帧索引 t（监督目标为 t+1）", fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    width = 50 if budget == 500 else 100
    figure.suptitle(
        f"H1 十条训练风况逐 epoch 溯源：{budget} 次全点数更新\n"
        f"散点为实际抽中的 transition（颜色为帧索引）；粗线为三 seeds 的每 {width} updates 分箱中位 MSE",
        fontsize=15, fontweight="bold", y=0.975,
    )
    output = OUTPUT / f"{budget}_update_train_loss_by_wind_zh"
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
    for budget in RUN_ROOTS:
        make_figure(budget, traces, trajectory_order[budget])
    manifest = {
        "generated_by": str(Path(__file__).resolve()),
        "sources": {str(budget): str(path) for budget, path in RUN_ROOTS.items()},
        "trace_rows": len(traces),
        "training_winds": trajectory_order,
        "sampling_contract": "same seed and epoch select the same transition across all four models",
        "scatter_color": "input frame index t; supervised target is frame t+1",
        "trend": "median across all three seeds within 50-update bins (500) or 100-update bins (1500)",
        "outputs": [str(path) for path in sorted(OUTPUT.glob("*.png"))],
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
