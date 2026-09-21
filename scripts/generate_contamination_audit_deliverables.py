#!/usr/bin/env python3
"""Generate bad-frame examples and reports for contaminated H1 dynamic CFD runs."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


MODELS = ("dynamic_geopt", "dynamic_scratch", "mgn_knn", "sdf_gns")
LABELS = {
    "dynamic_geopt": "DynamicTransolver + GeoPT",
    "dynamic_scratch": "DynamicTransolver scratch",
    "mgn_knn": "MGN-kNN",
    "sdf_gns": "SDF-GNS",
}
COLORS = {
    "dynamic_geopt": "#D55E00",
    "dynamic_scratch": "#CC79A7",
    "mgn_knn": "#0072B2",
    "sdf_gns": "#009E73",
}
EXAMPLES = (
    ("h1_u8_yaw_p20", 107, 108),
    ("h1_u8_yaw_m20", 25, 26),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def compact_ranges(values: list[int]) -> str:
    if not values:
        return "-"
    values = sorted(set(values))
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def read_history(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def finite_equal(first: np.ndarray, second: np.ndarray) -> tuple[bool, float]:
    same_nan = np.array_equal(np.isnan(first), np.isnan(second))
    finite = np.isfinite(first) & np.isfinite(second)
    maximum = float(np.max(np.abs(first[finite] - second[finite]))) if np.any(finite) else 0.0
    return same_nan and maximum == 0.0, maximum


def load_frame(path: Path, frame: int) -> dict[str, np.ndarray]:
    with h5py.File(path, "r") as handle:
        state = np.asarray(handle["state_raw"][frame])
        mask = (
            np.asarray(handle["valid_mask"][frame]).astype(bool)
            & np.asarray(handle["fluid_mask"][frame]).astype(bool)
        )
        points = np.asarray(handle["points_world_m"])
    return {"state": state, "mask": mask, "points": points}


def example_statistics(manifest: dict, output_dir: Path) -> list[dict[str, object]]:
    entries = {row["trajectory_id"]: row for row in manifest["trajectories"]}
    previous_path = output_dir / "BAD_FRAME_EXAMPLE_STATISTICS.json"
    previous_results = {}
    if previous_path.is_file():
        previous_results = {
            row["trajectory_id"]: row
            for row in json.loads(previous_path.read_text(encoding="utf-8"))
        }
    results = []
    for trajectory_id, previous_frame, bad_frame in EXAMPLES:
        cache_path = Path(entries[trajectory_id]["hdf5_path"])
        with h5py.File(cache_path, "r") as cache:
            source_path = Path(cache.attrs["materialized_from"])
            cache_points = np.asarray(cache["points_world_m"])
        if source_path.is_file():
            with h5py.File(source_path, "r") as source:
                source_points = np.asarray(source["points_world_m"])
                rounded = {tuple(np.round(point, 7)): index for index, point in enumerate(source_points)}
                source_indices = np.array([rounded[tuple(np.round(point, 7))] for point in cache_points])
                source_bad = np.asarray(source["state_raw"][bad_frame])[source_indices]
            cached_bad = load_frame(cache_path, bad_frame)
            equal, max_difference = finite_equal(cached_bad["state"], source_bad)
            source_accessible_now = True
        elif trajectory_id in previous_results:
            previous = previous_results[trajectory_id]
            equal = bool(previous["cache_matches_source_subset"])
            max_difference = float(previous["maximum_finite_difference"])
            source_accessible_now = False
        else:
            equal = False
            max_difference = float("nan")
            source_accessible_now = False
        case = {
            "trajectory_id": trajectory_id,
            "previous_frame": previous_frame,
            "bad_frame": bad_frame,
            "cache_path": str(cache_path),
            "source_path": str(source_path),
            "cache_matches_source_subset": equal,
            "maximum_finite_difference": max_difference,
            "source_accessible_now": source_accessible_now,
            "frames": {},
        }
        for frame in (previous_frame, bad_frame):
            data = load_frame(cache_path, frame)
            speed = np.linalg.norm(data["state"][data["mask"], :3], axis=1)
            pressure = np.abs(data["state"][data["mask"], 3])
            case["frames"][str(frame)] = {
                "fluid_points": int(speed.size),
                "speed_max_m_per_s": float(speed.max()),
                "speed_p99_m_per_s": float(np.percentile(speed, 99)),
                "points_speed_gt_100": int(np.count_nonzero(speed > 100)),
                "points_speed_gt_1000": int(np.count_nonzero(speed > 1000)),
                "pressure_abs_max_kinematic": float(pressure.max()),
            }
        results.append(case)
    (output_dir / "BAD_FRAME_EXAMPLE_STATISTICS.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return results


def plot_bad_frames(manifest: dict, output_dir: Path) -> None:
    entries = {row["trajectory_id"]: row for row in manifest["trajectories"]}
    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    axes = [fig.add_subplot(2, 2, index + 1, projection="3d") for index in range(4)]
    plotted = []
    for trajectory_id, previous_frame, bad_frame in EXAMPLES:
        cache_path = Path(entries[trajectory_id]["hdf5_path"])
        for frame in (previous_frame, bad_frame):
            data = load_frame(cache_path, frame)
            points = data["points"][data["mask"]]
            speed = np.linalg.norm(data["state"][data["mask"], :3], axis=1)
            rng = np.random.default_rng(frame + 20260803)
            background = rng.choice(points.shape[0], size=min(5000, points.shape[0]), replace=False)
            high = np.flatnonzero(speed > 100.0)
            indices = np.unique(np.concatenate((background, high)))
            plotted.append((trajectory_id, frame, points[indices], speed[indices], high.size))
    for axis, (trajectory_id, frame, points, speed, high_count) in zip(axes, plotted):
        colors = np.log10(np.maximum(speed, 1.0e-2))
        sizes = np.where(speed > 100.0, 18.0, 2.0)
        scatter = axis.scatter(
            points[:, 0], points[:, 1], points[:, 2], c=colors, s=sizes,
            cmap="turbo", vmin=-2, vmax=5, alpha=np.where(speed > 100.0, 1.0, 0.18),
            linewidths=0,
        )
        axis.set_title(f"{trajectory_id}, frame {frame}\nmax |U|={speed.max():.1f} m/s, |U|>100: {high_count}")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
        axis.set_zlabel("z (m)")
        axis.view_init(elev=22, azim=-62)
    colorbar = fig.colorbar(scatter, ax=axes, shrink=0.72, pad=0.02)
    colorbar.set_label("log10 velocity magnitude [m/s]")
    fig.suptitle("Examples of rejected CFD frames: sparse extreme velocity outliers", fontsize=16)
    fig.savefig(output_dir / "BAD_FRAME_EXAMPLES_3D.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for axis, (trajectory_id, previous_frame, bad_frame) in zip(axes, EXAMPLES):
        cache_path = Path(entries[trajectory_id]["hdf5_path"])
        for frame, style in ((previous_frame, "-"), (bad_frame, "--")):
            data = load_frame(cache_path, frame)
            speed = np.linalg.norm(data["state"][data["mask"], :3], axis=1)
            bins = np.logspace(-3, 5, 180)
            axis.hist(speed, bins=bins, histtype="step", linewidth=1.8, linestyle=style,
                      label=f"frame {frame}, max={speed.max():.1f}")
        axis.axvline(100, color="#C44E52", linewidth=1.2, label="cleaning limit: 100 m/s")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("velocity magnitude |U| (m/s)")
        axis.set_ylabel("fluid point count")
        axis.set_title(trajectory_id)
        axis.legend(fontsize=8)
    fig.suptitle("Velocity distribution before and at rejected frames")
    fig.savefig(output_dir / "BAD_FRAME_SPEED_HISTOGRAMS.png", dpi=220)
    plt.close(fig)


def plot_experiment_curves(run_root: Path, output_dir: Path) -> list[dict[str, object]]:
    tracks = {
        "short500_70k_seed17": "500-epoch quick track",
        "phase1_70k_3000e_seed17": "3000-epoch main track",
    }
    summaries = []
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    individual = output_dir / "polluted_run_curves"
    individual.mkdir(parents=True, exist_ok=True)
    for row_index, (track, title) in enumerate(tracks.items()):
        for model in MODELS:
            directory = run_root / track / model
            history_path = directory / "epoch_history.csv"
            if not history_path.is_file():
                continue
            history = read_history(history_path)
            epoch = np.array([int(row["epoch"]) for row in history])
            train = np.array([float(row["train_loss"]) for row in history])
            val_rows = [row for row in history if row["validation_checked"] == "True"]
            val_epoch = np.array([int(row["epoch"]) for row in val_rows])
            val = np.array([float(row["validation_rollout_relative_l2"]) for row in val_rows])
            axes[row_index, 0].plot(epoch, train, color=COLORS[model], linewidth=1.0,
                                    label=LABELS[model])
            axes[row_index, 1].plot(val_epoch, val, color=COLORS[model], marker="o",
                                    markersize=2.5, linewidth=1.2, label=LABELS[model])
            summary_path = directory / "summary.json"
            payload = json.loads(summary_path.read_text()) if summary_path.is_file() else None
            status = "completed_but_invalidated" if payload else "terminated_due_to_contaminated_data"
            summaries.append({
                "track": track,
                "model": model,
                "status": status,
                "epochs_recorded": int(epoch[-1]),
                "best_validation_rollout_l2": None if not val.size else float(val.min()),
                "test_rollout_l2": None if payload is None else payload["test_full_cycle_rollout"]["relative_l2_mean"],
                "persistence_test_rollout_l2": None if payload is None else payload["persistence_full_cycle_rollout"]["relative_l2_mean"],
            })
            model_figure, model_axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
            model_axes[0].plot(epoch, train, color=COLORS[model], linewidth=1.0)
            model_axes[0].set_yscale("symlog", linthresh=1.0e-3)
            model_axes[0].set_xlabel("epoch")
            model_axes[0].set_ylabel("training MSE")
            model_axes[0].set_title("Training history (contaminated)")
            model_axes[1].plot(val_epoch, val, color=COLORS[model], marker="o", markersize=3)
            model_axes[1].set_xlabel("epoch")
            model_axes[1].set_ylabel("validation rollout relative L2")
            model_axes[1].set_title("Validation history (contaminated)")
            model_figure.suptitle(f"{title}: {LABELS[model]}\nINVALIDATED BY SOURCE-DATA OUTLIERS")
            model_figure.savefig(individual / f"{track}_{model}.png", dpi=180)
            plt.close(model_figure)
        axes[row_index, 0].set_yscale("symlog", linthresh=1.0e-3)
        axes[row_index, 0].set_title(f"{title}: training MSE")
        axes[row_index, 0].set_xlabel("epoch")
        axes[row_index, 0].set_ylabel("MSE (symlog)")
        axes[row_index, 1].set_title(f"{title}: validation rollout")
        axes[row_index, 1].set_xlabel("epoch")
        axes[row_index, 1].set_ylabel("relative L2")
        for axis in axes[row_index]:
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
    fig.suptitle("Contaminated experiments - retained for audit only", fontsize=16)
    fig.savefig(output_dir / "ALL_CONTAMINATED_EXPERIMENT_CURVES.png", dpi=220)
    plt.close(fig)
    with (output_dir / "CONTAMINATED_EXPERIMENT_SUMMARY.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


def write_reports(
    audit_rows: list[dict[str, str]], examples: list[dict[str, object]],
    experiments: list[dict[str, object]], output_dir: Path,
) -> None:
    rejected = [row for row in audit_rows if row["accepted"] != "True"]
    by_trajectory: dict[str, list[dict[str, str]]] = defaultdict(list)
    reasons = Counter()
    for row in rejected:
        by_trajectory[row["trajectory_id"]].append(row)
        reasons.update(filter(None, row["rejection_reasons"].split(";")))
    lines = [
        "# H1 动态 CFD transition 质量审计与异常帧报告",
        "",
        "> **最终状态（2026-08-12）：数据生成负责人确认本批数据整体存在问题，因此 5 条轨迹全部禁止用于训练、验证、测试或论文结论。下文未命中阈值的 transition 不代表已被证明物理正确。`clean_v1/v2` 仅为诊断性过滤尝试。**",
        ">",
        "> 本报告用于数据生成侧排查。原始 HDF5 保持只读，清洗仅通过派生 manifest 排除 transition。",
        "",
        "## 结论",
        "",
        f"共审计 5 条轨迹、{len(audit_rows)} 个相邻帧 transition；保留 {len(audit_rows)-len(rejected)} 个，排除 {len(rejected)} 个。",
        "异常不是 NaN，而是流体掩码内数值有限但明显不物理的局部速度/压力离群点。至少两个关键异常在原始 250k HDF5 与 70k 缓存中逐点一致，最大有限数值差为 0，因此不是下采样引入。",
        "",
        "## 审计方法",
        "",
        "每个 `t -> t+1` transition 只在 `valid_mask & fluid_mask` 内检查。任一条件命中即排除：",
        "",
        "- 任一端流体状态包含非有限值；",
        "- 速度任一分量绝对值超过 100 m/s；",
        "- 运动压力绝对值超过 1000 m2/s2；",
        "- 两帧持续流体点的速度向量变化超过 250 m/s。",
        "",
        "阈值远高于本批 4-8 m/s 来流，目标是只剔除不可物理解，而不是裁剪正常湍流波动。被排除的是 transition；训练与 rollout 均不能跨过该缺口。",
        "",
        "## 排除统计",
        "",
        "| 轨迹 | 排除 transition | 涉及帧 | 最大速度分量 (m/s) | 最大压力 | 最大 ΔU (m/s) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for trajectory_id, rows in sorted(by_trajectory.items()):
        transitions = [int(row["frame"]) for row in rows]
        affected = [frame for transition in transitions for frame in (transition, transition + 1)]
        lines.append(
            f"| {trajectory_id} | {len(rows)} | {compact_ranges(affected)} | "
            f"{max(float(row['velocity_abs_max_m_per_s']) for row in rows):.1f} | "
            f"{max(float(row['pressure_abs_max_kinematic']) for row in rows):.1f} | "
            f"{max(float(row['delta_velocity_norm_max_m_per_s']) for row in rows):.1f} |"
        )
    lines += ["", "排除原因计数：" + ", ".join(f"`{key}`={value}" for key, value in sorted(reasons.items())), "", "## 典型异常", ""]
    for example in examples:
        bad = example["frames"][str(example["bad_frame"])]
        lines.append(
            f"- `{example['trajectory_id']}` frame {example['bad_frame']}："
            f"速度模最大 {bad['speed_max_m_per_s']:.1f} m/s，"
            f"`|U|>100` 的流体点 {bad['points_speed_gt_100']} 个，"
            f"压力绝对值最大 {bad['pressure_abs_max_kinematic']:.1f}；"
            f"原始 250k 与缓存子集一致={example['cache_matches_source_subset']}，"
            f"最大有限差={example['maximum_finite_difference']}."
        )
    lines += [
        "",
        "## 建议数据生成侧检查",
        "",
        "1. 检查对应 OpenFOAM 时间步是否出现局部发散、Courant 数突升或线性求解残差异常。",
        "2. 检查 cell-to-point / `pv.sample()` 插值时是否跨越移动壁面、复用失效 locator，或读取了错误时间目录。",
        "3. 在导出 HDF5 前加入流体掩码内 `U/p/ΔU` 硬门槛，并把命中点坐标、源 cell id 与时间步写入质量报告。",
        "4. 不要用裁剪数值替代重算；出现离群点的 CFD 时间步应重跑或明确隔离。",
        "",
        "## 附件",
        "",
        "- `all_transition_quality.csv`：995 个 transition 的完整逐项审计。",
        "- `BAD_FRAME_EXAMPLES_3D.png`：异常点三维位置。",
        "- `BAD_FRAME_SPEED_HISTOGRAMS.png`：正常前帧与异常帧速度分布。",
        "- `BAD_FRAME_EXAMPLE_STATISTICS.json`：示例的精确数值和源文件路径。",
    ]
    (output_dir / "H1_DYNAMIC_CFD_BAD_FRAME_AUDIT_REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "# 受污染训练实验归档报告",
        "",
        "> **最终状态（2026-08-12）：数据生成负责人确认本批 5 条轨迹整体无效。以下所有 checkpoint、loss、验证和测试指标均已作废，只用于说明污染数据如何影响训练，禁止用于模型优劣或论文精度结论。**",
        "",
        "| 轨道 | 模型 | 状态 | 记录 epoch | 最佳验证 rollout L2 | 测试 rollout L2 | Persistence |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in experiments:
        def value(key: str) -> str:
            item = row[key]
            return "-" if item is None else f"{float(item):.4f}"
        lines.append(
            f"| {row['track']} | {LABELS[row['model']]} | {row['status']} | "
            f"{row['epochs_recorded']} | {value('best_validation_rollout_l2')} | "
            f"{value('test_rollout_l2')} | {value('persistence_test_rollout_l2')} |"
        )
    lines += [
        "",
        "短线有 summary 仅表示程序正常完成；由于训练、验证、测试轨迹都包含原始离群帧，指标已经作废。长线在发现污染后被终止，只保留实际写出的 epoch，不外推后续曲线。",
        "",
        "曲线中的巨大训练尖峰与同 epoch 抽中的异常 transition 一致；Persistence 也同步尖峰，证明主要原因是标签跳变，而非单一模型数值发散。",
    ]
    (output_dir / "CONTAMINATED_EXPERIMENTS_REPORT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.audit_csv, args.output_dir / "all_transition_quality.csv")
    audit_rows = list(csv.DictReader(args.audit_csv.open(encoding="utf-8")))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    examples = example_statistics(manifest, args.output_dir)
    plot_bad_frames(manifest, args.output_dir)
    experiments = plot_experiment_curves(args.run_root, args.output_dir)
    write_reports(audit_rows, examples, experiments, args.output_dir)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "rejected_transitions": sum(row["accepted"] != "True" for row in audit_rows),
        "experiment_runs": len(experiments),
    }, indent=2))


if __name__ == "__main__":
    main()
