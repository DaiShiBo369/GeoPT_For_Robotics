#!/usr/bin/env python3
"""Aggregate completed 199-step H1 test rollouts and render per-wind curves."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOTS = {
    500: Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_500update_full_v1"),
    1500: Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_1500update_full_v1"),
}
MODELS = {
    "dynamic_geopt": ("DynamicTransolver + GeoPT 预训练", "#D55E00"),
    "dynamic_scratch": ("DynamicTransolver 随机初始化", "#CC79A7"),
    "mgn_knn": ("MGN-kNN", "#0072B2"),
    "sdf_gns": ("SDF-GNS", "#009E73"),
}
SEEDS = (17, 29, 43)
FONT_CANDIDATES = (
    ROOT / "docs/assets/fonts/NotoSansCJKsc-Regular.otf",
    Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/docs/assets/fonts/NotoSansCJKsc-Regular.otf"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
            "h1_16wind_deferred_test_rollouts_20260816/report"
        ),
    )
    return parser.parse_args()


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


def wind_key(trajectory_id: str) -> tuple[int, int]:
    pieces = trajectory_id.split("_")
    speed = int(pieces[1][1:])
    yaw_text = pieces[-1]
    yaw = -int(yaw_text[1:]) if yaw_text.startswith("m") else int(yaw_text[1:])
    return speed, yaw


def wind_title(trajectory_id: str) -> str:
    speed, yaw = wind_key(trajectory_id)
    return f"测试来流 {speed} m/s，偏航 {yaw:+d}°"


def load_evaluations() -> dict[int, dict[str, dict[int, dict]]]:
    evaluations = {}
    missing = []
    for budget, root in RUN_ROOTS.items():
        evaluations[budget] = {}
        for model in MODELS:
            evaluations[budget][model] = {}
            for seed in SEEDS:
                path = root / "runs" / model / f"seed_{seed}" / "final_evaluation.json"
                if not path.is_file():
                    missing.append(str(path))
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("status") != "completed":
                    raise ValueError(f"incomplete final evaluation: {path}")
                if int(payload["epochs_completed"]) != budget:
                    raise ValueError(f"wrong epoch budget in {path}: {payload['epochs_completed']}")
                evaluations[budget][model][seed] = payload
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} final evaluations; first={missing[0]}")
    return evaluations


def trajectories(payload: dict, key: str) -> dict[str, dict]:
    rows = payload[key]["trajectories"]
    result = {row["trajectory_id"]: row for row in rows}
    if len(result) != 4 or any(int(row["steps"]) != 199 for row in result.values()):
        raise ValueError(f"expected four 199-step trajectories in {key}")
    for trajectory_id, row in result.items():
        for metric in ("per_step_mse", "per_step_relative_l2"):
            values = np.asarray(row[metric], dtype=np.float64)
            if values.shape != (199,) or not np.isfinite(values).all():
                raise ValueError(f"invalid {metric} for {trajectory_id} in {key}")
    return result


def write_step_csv(evaluations: dict, output: Path) -> None:
    fields = ("budget", "model", "seed", "trajectory_id", "step", "relative_l2", "mse")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for budget in sorted(evaluations):
            for model in MODELS:
                for seed in SEEDS:
                    by_wind = trajectories(
                        evaluations[budget][model][seed], "test_full_cycle_rollout",
                    )
                    for trajectory_id in sorted(by_wind, key=wind_key):
                        row = by_wind[trajectory_id]
                        for step, (relative_l2, mse) in enumerate(zip(
                            row["per_step_relative_l2"], row["per_step_mse"],
                        ), start=1):
                            writer.writerow({
                                "budget": budget,
                                "model": model,
                                "seed": seed,
                                "trajectory_id": trajectory_id,
                                "step": step,
                                "relative_l2": relative_l2,
                                "mse": mse,
                            })


def aggregate_rows(evaluations: dict) -> list[dict]:
    rows = []
    for budget in sorted(evaluations):
        for model in MODELS:
            rollout_means, final_means = [], []
            model_curves = []
            for seed in SEEDS:
                payload = evaluations[budget][model][seed]["test_full_cycle_rollout"]
                rollout_means.append(float(payload["relative_l2_mean"]))
                final_means.append(float(np.mean([
                    trajectory["relative_l2_final"] for trajectory in payload["trajectories"]
                ])))
                model_curves.extend([
                    trajectory["per_step_relative_l2"] for trajectory in payload["trajectories"]
                ])
            first = evaluations[budget][model][SEEDS[0]]
            persistence_curves = [
                trajectory["per_step_relative_l2"]
                for trajectory in trajectories(
                    first, "persistence_full_cycle_rollout",
                ).values()
            ]
            model_curve = np.mean(np.asarray(model_curves, dtype=np.float64), axis=0)
            persistence_curve = np.mean(
                np.asarray(persistence_curves, dtype=np.float64), axis=0,
            )
            worse = np.flatnonzero(model_curve > persistence_curve)
            rows.append({
                "budget": budget,
                "model": model,
                "runs": len(SEEDS),
                "test_first25_relative_l2_mean": float(model_curve[:25].mean()),
                "test_rollout_relative_l2_mean": float(np.mean(rollout_means)),
                "test_rollout_relative_l2_std": float(np.std(rollout_means)),
                "test_final_relative_l2_mean": float(np.mean(final_means)),
                "test_final_relative_l2_std": float(np.std(final_means)),
                "persistence_first25_relative_l2_mean": float(persistence_curve[:25].mean()),
                "persistence_rollout_relative_l2_mean": float(persistence_curve.mean()),
                "first_worse_than_persistence_step": ""
                if worse.size == 0 else int(worse[0] + 1),
            })
    return rows


def write_summary_csv(rows: list[dict], output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style_axis(axis: plt.Axes) -> None:
    axis.set_yscale("log")
    axis.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9)


def make_budget_figure(budget: int, evaluations: dict, output: Path) -> None:
    first = evaluations[budget][next(iter(MODELS))][SEEDS[0]]
    wind_ids = sorted(trajectories(first, "test_full_cycle_rollout"), key=wind_key)
    persistence = trajectories(first, "persistence_full_cycle_rollout")
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.17, hspace=0.29, wspace=0.16)
    steps = np.arange(1, 200)
    for axis, trajectory_id in zip(axes.flat, wind_ids):
        for model, (label, color) in MODELS.items():
            matrix = np.stack([
                np.asarray(trajectories(
                    evaluations[budget][model][seed], "test_full_cycle_rollout",
                )[trajectory_id]["per_step_relative_l2"], dtype=np.float64)
                for seed in SEEDS
            ])
            for values in matrix:
                axis.plot(steps, values, color=color, linewidth=0.8, alpha=0.25)
            mean, std = matrix.mean(axis=0), matrix.std(axis=0)
            positive_floor = matrix[matrix > 0].min() * 0.8
            axis.plot(steps, mean, color=color, linewidth=2.1, label=label)
            axis.fill_between(
                steps, np.maximum(mean - std, positive_floor), mean + std,
                color=color, alpha=0.10, linewidth=0,
            )
        axis.plot(
            steps,
            persistence[trajectory_id]["per_step_relative_l2"],
            color="#42484F",
            linewidth=1.8,
            linestyle="--",
            label="Persistence",
        )
        axis.set_title(wind_title(trajectory_id), fontsize=11.5, fontweight="bold")
        style_axis(axis)
    for axis in axes[-1]:
        axis.set_xlabel("纯自回归步数", fontsize=10)
    for axis in axes[:, 0]:
        axis.set_ylabel("测试集 relative L2", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.055),
        ncol=5, frameon=False, fontsize=9.2,
    )
    figure.suptitle(
        f"H1 四条隔离测试风况：{budget}-update best checkpoint 的 199 步纯自回归 rollout\n"
        "细线为各 seed，粗线为三 seeds 均值，阴影为 ±1 标准差",
        fontsize=14.5, fontweight="bold", y=0.965,
    )
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def write_report(rows: list[dict], output_dir: Path) -> None:
    lines = [
        "# H1 16 风况测试集 199 步自回归结果", "",
        "> 仅在 24 个 best checkpoints 全部完成后生成；测试风况与训练/验证轨迹隔离。", "",
        "## 聚合指标", "",
        "| Budget | 模型 | first-25 L2 | full-cycle L2 | persistence full-cycle | final-step L2 | 首次差于 persistence |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        label = MODELS[row["model"]][0]
        lines.append(
            f"| {row['budget']} | {label} | "
            f"{row['test_first25_relative_l2_mean']:.6f} | "
            f"{row['test_rollout_relative_l2_mean']:.6f} ± {row['test_rollout_relative_l2_std']:.6f} | "
            f"{row['persistence_rollout_relative_l2_mean']:.6f} | "
            f"{row['test_final_relative_l2_mean']:.6f} ± {row['test_final_relative_l2_std']:.6f} |"
            f" {row['first_worse_than_persistence_step'] or '未超过'} |"
        )
    lines.extend(["", "## 逐步误差曲线", ""])
    for budget in (500, 1500):
        lines.extend([
            f"### {budget}-update", "",
            f"![{budget}-update test rollout]({budget}_update_test_long_rollout_relative_l2_zh.png)", "",
        ])
    (output_dir / "TEST_LONG_ROLLOUT_REPORT_ZH.md").write_text(
        "\n".join(lines), encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    evaluations = load_evaluations()
    write_step_csv(evaluations, args.output_dir / "test_rollout_per_step.csv")
    rows = aggregate_rows(evaluations)
    write_summary_csv(rows, args.output_dir / "test_rollout_summary.csv")
    for budget in RUN_ROOTS:
        make_budget_figure(
            budget, evaluations, args.output_dir / f"{budget}_update_test_long_rollout_relative_l2_zh",
        )
    write_report(rows, args.output_dir)
    manifest = {
        "generated_by": str(Path(__file__).resolve()),
        "completed_evaluations": len(RUN_ROOTS) * len(MODELS) * len(SEEDS),
        "budgets": list(RUN_ROOTS),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "rollout_steps_per_test_wind": 199,
        "outputs": [str(path) for path in sorted(args.output_dir.iterdir())],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
