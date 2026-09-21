#!/usr/bin/env python3
"""Aggregate and visualize the H1 16-wind wind-normalized-loss ablation.

Compares the new normalized-loss matrix and the parameter-matched DynamicTransolver
against the completed original 1500-update matrix. Produces tables, per-step
rollout curves, per-wind training-loss diagnostics and summary figures.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
CONTROL_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1"
)
NORM_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_fullpoint_1500update_wind_normalized_loss_v1"
)
DS_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_transolver_mgn_param_match_1500update_v1"
)
OUT_DIR = ROOT / "docs" / "h1_16wind_normloss_results_20260817"
FIG_DIR = ROOT / "docs" / "figures" / "h1_16wind_normloss_results_20260817"

MODELS = {
    "dynamic_geopt": ("DynamicTransolver+GeoPT", "#D55E00"),
    "dynamic_scratch": ("DynamicTransolver Scratch", "#CC79A7"),
    "mgn_knn": ("MGN-kNN", "#0072B2"),
    "sdf_gns": ("SDF-GNS", "#009E73"),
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
    plt.rcParams.update(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def wind_key(trajectory_id: str) -> tuple[int, int]:
    pieces = trajectory_id.split("_")
    speed = int(pieces[1][1:])
    yaw_text = pieces[-1]
    yaw = -int(yaw_text[1:]) if yaw_text.startswith("m") else int(yaw_text[1:])
    return speed, yaw


def wind_title(trajectory_id: str) -> str:
    speed, yaw = wind_key(trajectory_id)
    return f"{speed} m/s，偏航 {yaw:+d}°"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_evaluations(root: Path, models: dict[str, tuple], label: str) -> dict[str, dict[str, dict]]:
    evaluations: dict[str, dict[str, dict]] = {label: {}}
    for model in models:
        evaluations[label][model] = {}
        for seed in SEEDS:
            path = root / "runs" / model / f"seed_{seed}" / "final_evaluation.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = read_json(path)
            if payload.get("status") != "completed":
                raise ValueError(f"incomplete evaluation: {path}")
            evaluations[label][model][seed] = payload
    return evaluations


def trajectory_map(payload: dict, key: str) -> dict[str, dict]:
    rows = payload[key]["trajectories"]
    result = {row["trajectory_id"]: row for row in rows}
    if len(result) != 4 or any(int(row["steps"]) != 199 for row in result.values()):
        raise ValueError(f"expected four 199-step trajectories in {key}")
    return result


def first_worse_than_persistence(model_values: np.ndarray, persistence_values: np.ndarray) -> int | None:
    worse = np.flatnonzero(model_values > persistence_values)
    return None if worse.size == 0 else int(worse[0] + 1)


def persistence_curves(control: dict[str, dict[str, dict]], model: str, seed: int) -> dict[str, np.ndarray]:
    return {
        trajectory_id: np.asarray(row["per_step_relative_l2"], dtype=np.float64)
        for trajectory_id, row in trajectory_map(
            control[model][seed], "persistence_full_cycle_rollout"
        ).items()
    }


def aggregate_test_rows(
    control: dict[str, dict[str, dict]],
    normalized: dict[str, dict[str, dict]],
) -> list[dict]:
    rows = []
    for experiment, evaluations in (("control", control), ("normalized", normalized)):
        for model in MODELS:
            rollout_means, first25_means, final_means = [], [], []
            crossing_values: list[int] = []
            crossing_none = 0
            for seed in SEEDS:
                payload = evaluations[model][seed]
                rollout = trajectory_map(payload, "test_full_cycle_rollout")
                persistence = persistence_curves(control, model, seed)
                rollout_means.append(payload["test_full_cycle_rollout"]["relative_l2_mean"])
                first25_values = []
                final_values = []
                for trajectory_id in sorted(rollout, key=wind_key):
                    model_values = np.asarray(
                        rollout[trajectory_id]["per_step_relative_l2"], dtype=np.float64
                    )
                    first25_values.extend(model_values[:25].tolist())
                    final_values.append(model_values[-1])
                    crossing = first_worse_than_persistence(
                        model_values, persistence[trajectory_id]
                    )
                    if crossing is None:
                        crossing_none += 1
                    else:
                        crossing_values.append(crossing)
                first25_means.append(float(np.mean(first25_values)))
                final_means.append(float(np.mean(final_values)))
            persistence_payload = control[model][SEEDS[0]]["persistence_full_cycle_rollout"]
            persistence_all = np.concatenate(
                [
                    np.asarray(row["per_step_relative_l2"], dtype=np.float64)
                    for row in persistence_payload["trajectories"]
                ]
            )
            rows.append(
                {
                    "experiment": experiment,
                    "model": model,
                    "runs": len(SEEDS),
                    "test_first25_relative_l2_mean": float(np.mean(first25_means)),
                    "test_first25_relative_l2_std": float(np.std(first25_means)),
                    "test_rollout_relative_l2_mean": float(np.mean(rollout_means)),
                    "test_rollout_relative_l2_std": float(np.std(rollout_means)),
                    "test_final_relative_l2_mean": float(np.mean(final_means)),
                    "test_final_relative_l2_std": float(np.std(final_means)),
                    "persistence_first25_relative_l2_mean": float(persistence_all[:25].mean()),
                    "persistence_rollout_relative_l2_mean": float(persistence_all.mean()),
                    "persistence_final_relative_l2_mean": float(
                        np.mean(
                            [
                                np.asarray(row["per_step_relative_l2"], dtype=np.float64)[-1]
                                for row in persistence_payload["trajectories"]
                            ]
                        )
                    ),
                    "first_worse_than_persistence_step_mean": (
                        float(np.mean(crossing_values)) if crossing_values else None
                    ),
                    "first_worse_than_persistence_step_min": (
                        int(np.min(crossing_values)) if crossing_values else None
                    ),
                    "never_worse_than_persistence_wind_seed_count": crossing_none,
                }
            )
    return rows


def load_train_history(root: Path, model: str, seed: int) -> list[dict]:
    path = root / "runs" / model / f"seed_{seed}" / "epoch_history.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def train_loss_rows(normalized_root: Path) -> list[dict]:
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            history = load_train_history(normalized_root, model, seed)
            if len(history) != 1500:
                raise ValueError(f"expected 1500 rows in {model}/seed_{seed}, got {len(history)}")
            early = history[:500]
            late = history[1000:]
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "early_raw_mean": statistics.mean(float(row["train_loss_raw"]) for row in early),
                    "late_raw_mean": statistics.mean(float(row["train_loss_raw"]) for row in late),
                    "late_balanced_mean": statistics.mean(
                        float(row["train_loss_balanced"]) for row in late
                    ),
                    "late_ratio_mean": statistics.mean(
                        float(row["train_loss_over_persistence"]) for row in late
                    ),
                    "mean_epoch_seconds": statistics.mean(
                        float(row["epoch_seconds"]) for row in history
                    ),
                    "total_seconds": float(history[-1]["cumulative_seconds"]),
                    "peak_memory_mb": max(
                        float(row["peak_cuda_memory_allocated_mb"])
                        for row in history
                        if row["peak_cuda_memory_allocated_mb"] not in ("", "None")
                    ),
                }
            )
    return rows


def per_wind_train_rows(normalized_root: Path) -> list[dict]:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    balanced_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    ratio_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for model in MODELS:
        for seed in SEEDS:
            for row in load_train_history(normalized_root, model, seed):
                trajectory_id = row["train_trajectory_id"]
                key = (model, trajectory_id)
                groups[key].append(float(row["train_loss_raw"]))
                balanced_groups[key].append(float(row["train_loss_balanced"]))
                ratio_groups[key].append(float(row["train_loss_over_persistence"]))
    rows = []
    for (model, trajectory_id), values in groups.items():
        values_array = np.asarray(values, dtype=np.float64)
        rows.append(
            {
                "model": model,
                "trajectory_id": trajectory_id,
                "samples": len(values_array),
                "raw_mse_mean": float(values_array.mean()),
                "raw_mse_median": float(np.median(values_array)),
                "raw_mse_early_mean": float(values_array[: int(len(values_array) / 3)].mean()),
                "raw_mse_late_mean": float(values_array[-int(len(values_array) / 3) :].mean()),
                "balanced_loss_mean": float(np.mean(balanced_groups[(model, trajectory_id)])),
                "raw_over_persistence_mean": float(np.mean(ratio_groups[(model, trajectory_id)])),
            }
        )
    return rows


def style_axis(axis: plt.Axes) -> None:
    axis.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9)


def rollout_curves_figure(
    control: dict[str, dict[str, dict]],
    normalized: dict[str, dict[str, dict]],
    output: Path,
) -> None:
    wind_ids = sorted(
        trajectory_map(control["dynamic_geopt"][SEEDS[0]], "test_full_cycle_rollout"),
        key=wind_key,
    )
    figure, axes = plt.subplots(4, 4, figsize=(18.5, 16.5), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.055, right=0.985, top=0.935, bottom=0.10, hspace=0.28, wspace=0.13)
    steps = np.arange(1, 200)
    for row_index, (model, (label, color)) in enumerate(MODELS.items()):
        for column_index, trajectory_id in enumerate(wind_ids):
            axis = axes[row_index][column_index]
            control_matrix = np.stack(
                [
                    np.asarray(
                        trajectory_map(
                            control[model][seed], "test_full_cycle_rollout"
                        )[trajectory_id]["per_step_relative_l2"],
                        dtype=np.float64,
                    )
                    for seed in SEEDS
                ]
            )
            normalized_matrix = np.stack(
                [
                    np.asarray(
                        trajectory_map(
                            normalized[model][seed], "test_full_cycle_rollout"
                        )[trajectory_id]["per_step_relative_l2"],
                        dtype=np.float64,
                    )
                    for seed in SEEDS
                ]
            )
            axis.plot(
                steps, control_matrix.mean(axis=0), color="#8A93A0",
                linewidth=1.8, linestyle="--", label="原 1500-update",
            )
            axis.plot(steps, normalized_matrix.mean(axis=0), color=color, linewidth=2.2, label="风况归一化 loss")
            axis.fill_between(
                steps,
                normalized_matrix.mean(axis=0) - normalized_matrix.std(axis=0),
                normalized_matrix.mean(axis=0) + normalized_matrix.std(axis=0),
                color=color, alpha=0.12, linewidth=0,
            )
            persistence = persistence_curves(control, model, SEEDS[0])[trajectory_id]
            axis.plot(steps, persistence, color="#34383F", linewidth=1.5, linestyle=":", label="Persistence")
            axis.set_yscale("log")
            style_axis(axis)
            if column_index == 0:
                axis.set_ylabel(label, fontsize=10.5, fontweight="bold")
            if row_index == 0:
                axis.set_title(wind_title(trajectory_id), fontsize=10.5, fontweight="bold")
    for axis in axes[-1]:
        axis.set_xlabel("纯自回归步数", fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.045),
        ncol=3, frameon=False, fontsize=9.5,
    )
    figure.suptitle(
        "H1 四条隔离测试风况：原 1500-update vs 风况归一化 loss 的 199 步 rollout\n"
        "实线为新实验三 seeds 均值（阴影 ±1 std），虚线为原实验，点线为 persistence",
        fontsize=14.5, fontweight="bold", y=0.985,
    )
    figure.savefig(output, dpi=210, bbox_inches="tight")
    plt.close(figure)


def summary_bars_figure(rows: list[dict], output: Path) -> None:
    metrics = (
        ("test_first25_relative_l2_mean", "test_first25_relative_l2_std", "前 25 步平均 L2"),
        ("test_rollout_relative_l2_mean", "test_rollout_relative_l2_std", "199 步平均 L2"),
        ("test_final_relative_l2_mean", "test_final_relative_l2_std", "第 199 步 L2"),
    )
    persistence_keys = {
        "test_first25_relative_l2_mean": "persistence_first25_relative_l2_mean",
        "test_rollout_relative_l2_mean": "persistence_rollout_relative_l2_mean",
        "test_final_relative_l2_mean": "persistence_final_relative_l2_mean",
    }
    figure, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), constrained_layout=True)
    x = np.arange(len(MODELS))
    width = 0.38
    for axis, (mean_key, std_key, title) in zip(axes, metrics):
        control_mean = [
            next(row[mean_key] for row in rows if row["experiment"] == "control" and row["model"] == model)
            for model in MODELS
        ]
        control_std = [
            next(row[std_key] for row in rows if row["experiment"] == "control" and row["model"] == model)
            for model in MODELS
        ]
        norm_mean = [
            next(row[mean_key] for row in rows if row["experiment"] == "normalized" and row["model"] == model)
            for model in MODELS
        ]
        norm_std = [
            next(row[std_key] for row in rows if row["experiment"] == "normalized" and row["model"] == model)
            for model in MODELS
        ]
        axis.bar(x - width / 2, control_mean, width, yerr=control_std, color="#C8CDD5", capsize=3, label="原 1500-update")
        axis.bar(x + width / 2, norm_mean, width, yerr=norm_std, color="#3C7DD9", capsize=3, label="风况归一化 loss")
        persistence_value = next(
            row[persistence_keys[mean_key]]
            for row in rows if row["experiment"] == "control"
        )
        axis.axhline(float(persistence_value), color="#34383F", linewidth=1.6, linestyle="--", label="Persistence")
        axis.set_xticks(x, [MODELS[model][0] for model in MODELS], rotation=15)
        axis.set_title(title, fontsize=11.5, fontweight="bold")
        style_axis(axis)
    axes[0].legend(frameon=False, fontsize=9)
    figure.suptitle("H1 16 风况测试集聚合误差：误差条为三 seeds 标准差", fontsize=14, fontweight="bold")
    figure.savefig(output, dpi=210, bbox_inches="tight")
    plt.close(figure)


def train_loss_by_wind_figure(rows: list[dict], output: Path) -> None:
    wind_ids = sorted({row["trajectory_id"] for row in rows}, key=wind_key)
    frozen_scales = {
        trajectory_id: entry["persistence_mse_median"]
        for trajectory_id, entry in read_json(
            NORM_ROOT / "train_wind_loss_scales.json"
        )["wind_conditions"].items()
    }
    figure, axes = plt.subplots(2, 5, figsize=(20, 9.4), sharey=False)
    figure.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.16, hspace=0.45, wspace=0.20)
    for axis, trajectory_id in zip(axes.flat, wind_ids):
        selected = [row for row in rows if row["trajectory_id"] == trajectory_id]
        x = np.arange(len(MODELS))
        early = [next(row["raw_mse_early_mean"] for row in selected if row["model"] == model) for model in MODELS]
        late = [next(row["raw_mse_late_mean"] for row in selected if row["model"] == model) for model in MODELS]
        balanced = [next(row["balanced_loss_mean"] for row in selected if row["model"] == model) for model in MODELS]
        width = 0.26
        axis.bar(x - width, early, width, color="#A8B2C0", label="早期 raw MSE")
        axis.bar(x, late, width, color="#D55E00", label="晚期 raw MSE")
        axis.bar(x + width, balanced, width, color="#3C7DD9", label="晚期 balanced loss")
        persistence = frozen_scales[trajectory_id]
        axis.axhline(persistence, color="#34383F", linewidth=1.2, linestyle="--")
        axis.set_yscale("log")
        axis.set_xticks(x, [MODELS[model][0] for model in MODELS], rotation=18, fontsize=7.5)
        axis.set_title(wind_title(trajectory_id), fontsize=9.5, fontweight="bold")
        style_axis(axis)
    axes[0][0].legend(frameon=False, fontsize=8)
    figure.suptitle(
        "十条训练风况的逐风况 loss 诊断（三 seeds 采样均值）\n"
        "虚线为该风况冻结 persistence 中位数 s_c；早期=epochs 1-500，晚期=epochs 1001-1500",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    figure.savefig(output, dpi=210, bbox_inches="tight")
    plt.close(figure)


def param_match_figure(normalized_rows: list[dict], output: Path) -> None:
    def load_match_run(seed: int) -> dict:
        return read_json(DS_ROOT / "runs" / "dynamic_scratch_param_matched" / f"seed_{seed}" / "final_evaluation.json")

    def control_run(model: str, seed: int) -> dict:
        return read_json(CONTROL_ROOT / "runs" / model / f"seed_{seed}" / "final_evaluation.json")

    arms = {
        "mgn_knn": ("MGN-kNN", "#0072B2"),
        "param_matched": ("等参数 DynamicTransolver Scratch", "#5B7DB1"),
        "dynamic_scratch": ("全尺寸 DynamicTransolver Scratch", "#CC79A7"),
        "dynamic_geopt": ("全尺寸 DynamicTransolver + GeoPT", "#D55E00"),
    }
    metrics = ("rollout_mean", "rollout_final", "validation_l2", "epoch_seconds")
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)
    for axis, metric in zip(axes, metrics):
        values, errors = [], []
        for arm, (label, color) in arms.items():
            if arm == "param_matched":
                payloads = [load_match_run(seed) for seed in SEEDS]
                rollout_means = [payload["test_full_cycle_rollout"]["relative_l2_mean"] for payload in payloads]
                finals = [payload["test_full_cycle_rollout"]["relative_l2_final_mean"] for payload in payloads]
                validations = [
                    read_json(DS_ROOT / "runs" / "dynamic_scratch_param_matched" / f"seed_{seed}" / "summary.json")[
                        "best_validation_rollout_relative_l2"
                    ]
                    for seed in SEEDS
                ]
                seconds = [
                    float(
                        load_train_history(DS_ROOT, "dynamic_scratch_param_matched", seed)[-1][
                            "cumulative_seconds"
                        ]
                    )
                    for seed in SEEDS
                ]
            else:
                payloads = [control_run(arm, seed) for seed in SEEDS]
                rollout_means = [payload["test_full_cycle_rollout"]["relative_l2_mean"] for payload in payloads]
                finals = [payload["test_full_cycle_rollout"]["relative_l2_final_mean"] for payload in payloads]
                validations = [
                    read_json(CONTROL_ROOT / "runs" / arm / f"seed_{seed}" / "summary.json")[
                        "best_validation_rollout_relative_l2"
                    ]
                    for seed in SEEDS
                ]
                seconds = [
                    float(
                        load_train_history(CONTROL_ROOT, arm, seed)[-1]["cumulative_seconds"]
                    )
                    for seed in SEEDS
                ]
            metric_values = {
                "rollout_mean": rollout_means,
                "rollout_final": finals,
                "validation_l2": validations,
                "epoch_seconds": seconds,
            }[metric]
            values.append(float(np.mean(metric_values)))
            errors.append(float(np.std(metric_values)))
        axis.bar(range(len(arms)), values, yerr=errors, color=[item[1] for item in arms.values()], capsize=4, alpha=0.9)
        axis.set_xticks(range(len(arms)), [item[0] for item in arms.values()], rotation=14, fontsize=8)
        axis.set_title(
            {
                "rollout_mean": "199 步 rollout 平均 L2",
                "rollout_final": "第 199 步 L2",
                "validation_l2": "best 25-step 验证 L2",
                "epoch_seconds": "总训练墙钟时间（秒）",
            }[metric],
            fontsize=10.5, fontweight="bold",
        )
        style_axis(axis)
    figure.suptitle("16 风况 1500-update：等参数 DynamicTransolver 与参照模型对比", fontsize=14, fontweight="bold")
    figure.savefig(output, dpi=210, bbox_inches="tight")
    plt.close(figure)


def write_report(
    rows: list[dict],
    train_rows: list[dict],
    wind_rows: list[dict],
    output_dir: Path,
    figure_dir: Path,
) -> None:
    lines = [
        "# H1 16 风况：风况归一化 loss 1500-update 消融结果", "",
        "> 唯一改动：训练 loss 乘冻结的风况尺度权重 w_c；数据、模型、采样器、优化器和预算与原 1500-update 实验一致。", "",
        "## 测试集 199 步 rollout 聚合", "",
        "| 实验 | 模型 | first-25 L2 | 199 步平均 L2 | 第199步 L2 | persistence | 首次差于 persistence |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        crossing = row["first_worse_than_persistence_step_mean"]
        crossing_text = (
            "未超过"
            if crossing is None
            else f"{row['first_worse_than_persistence_step_min']} (min)"
        )
        lines.append(
            f"| {'归一化' if row['experiment'] == 'normalized' else '原实验'} | {MODELS[row['model']][0]} | "
            f"{row['test_first25_relative_l2_mean']:.5f} ± {row['test_first25_relative_l2_std']:.5f} | "
            f"{row['test_rollout_relative_l2_mean']:.5f} ± {row['test_rollout_relative_l2_std']:.5f} | "
            f"{row['test_final_relative_l2_mean']:.5f} ± {row['test_final_relative_l2_std']:.5f} | "
            f"{row['persistence_rollout_relative_l2_mean']:.5f} | {crossing_text} |"
        )
    lines.extend(["", "## 训练 loss 与开销（三 seeds）", ""])
    lines.append("| 模型 | 早期 raw | 晚期 raw | 晚期 balanced | 晚期 raw/persistence | s/update | 总时间(s) | 峰值显存(MiB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        selected = [row for row in train_rows if row["model"] == model]
        lines.append(
            f"| {MODELS[model][0]} | "
            f"{statistics.mean(row['early_raw_mean'] for row in selected):.5f} | "
            f"{statistics.mean(row['late_raw_mean'] for row in selected):.5f} | "
            f"{statistics.mean(row['late_balanced_mean'] for row in selected):.5f} | "
            f"{statistics.mean(row['late_ratio_mean'] for row in selected):.4f} | "
            f"{statistics.mean(row['mean_epoch_seconds'] for row in selected):.2f} | "
            f"{statistics.mean(row['total_seconds'] for row in selected):.1f} | "
            f"{statistics.mean(row['peak_memory_mb'] for row in selected):.0f} |"
        )
    lines.extend(["", "## 图表", ""])
    figure_prefix = "../figures/h1_16wind_normloss_results_20260817"
    lines.append(f"![测试 rollout 曲线]({figure_prefix}/normloss_test_rollout_curves.png)")
    lines.append(f"![聚合误差条形图]({figure_prefix}/normloss_summary_bars.png)")
    lines.append(f"![逐风况训练 loss]({figure_prefix}/normloss_train_loss_by_wind.png)")
    lines.append(f"![等参数模型对比]({figure_prefix}/param_match_comparison.png)")
    (output_dir / "H1_16WIND_WIND_NORMALIZED_LOSS_RESULTS_ZH.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    control = load_evaluations(CONTROL_ROOT, MODELS, "control")["control"]
    normalized = load_evaluations(NORM_ROOT, MODELS, "normalized")["normalized"]
    rows = aggregate_test_rows(control, normalized)
    with (OUT_DIR / "test_rollout_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    train_rows = train_loss_rows(NORM_ROOT)
    with (OUT_DIR / "train_overhead_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(train_rows[0]))
        writer.writeheader()
        writer.writerows(train_rows)
    wind_rows = per_wind_train_rows(NORM_ROOT)
    with (OUT_DIR / "train_loss_by_wind.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(wind_rows[0]))
        writer.writeheader()
        writer.writerows(wind_rows)
    rollout_curves_figure(control, normalized, FIG_DIR / "normloss_test_rollout_curves.png")
    summary_bars_figure(rows, FIG_DIR / "normloss_summary_bars.png")
    train_loss_by_wind_figure(wind_rows, FIG_DIR / "normloss_train_loss_by_wind.png")
    param_match_figure(train_rows, FIG_DIR / "param_match_comparison.png")
    write_report(rows, train_rows, wind_rows, OUT_DIR, FIG_DIR)
    print(json.dumps({"rows": len(rows), "train_rows": len(train_rows), "wind_rows": len(wind_rows), "output": str(OUT_DIR)}, indent=2))


if __name__ == "__main__":
    main()
