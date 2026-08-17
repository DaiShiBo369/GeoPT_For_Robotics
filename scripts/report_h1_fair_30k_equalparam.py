#!/usr/bin/env python3
"""Report the equal-parameter DynamicTransolver early-H1 30k comparison."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


NEW_MODELS = {
    "dynamic_scratch_equalparam": ("等参数 DynamicTransolver scratch", "#CC79A7", "-"),
    "dynamic_geopt_truncated": ("等参数 DynamicTransolver + 截断 GeoPT init", "#D55E00", "-"),
}
REFERENCE_MODELS = {
    "dynamic_geopt": ("全尺寸 DynamicTransolver + GeoPT", "#F0A3A3"),
    "dynamic_scratch": ("全尺寸 DynamicTransolver scratch", "#B3A8C8"),
    "mgn_knn": ("MGN-kNN（原始实验）", "#7FB3D5"),
    "sdf_gns": ("SDF-GNS（原始实验）", "#7DD0A0"),
}
SEEDS = (17, 29, 43)
FONT = Path(__file__).resolve().parents[1] / "docs/assets/fonts/NotoSansCJKsc-Regular.otf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def configure_font() -> None:
    if FONT.is_file():
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def read_history(path: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return {key: np.asarray([float(row[key]) for row in rows]) for key in rows[0]}


def load_model(root: Path, model: str) -> dict[int, dict]:
    runs: dict[int, dict] = {}
    for seed in SEEDS:
        directory = root / model / f"seed_{seed}"
        summary = directory / "summary.json"
        history = directory / "epoch_history.csv"
        if summary.is_file() and history.is_file():
            runs[seed] = {
                "summary": json.loads(summary.read_text(encoding="utf-8")),
                "history": read_history(history),
            }
    return runs


def style(axis: plt.Axes) -> None:
    axis.grid(alpha=0.22, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)


def convergence_plot(new_runs: dict[str, dict[int, dict]], reference_runs: dict[str, dict[int, dict]], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(11.5, 6.2), constrained_layout=True)
    for model, (label, color, linestyle) in NEW_MODELS.items():
        for run in new_runs[model].values():
            axis.plot(
                run["history"]["epoch"], run["history"]["validation_relative_l2"],
                color=color, alpha=0.32, linewidth=0.9,
            )
    for model, (label, color) in REFERENCE_MODELS.items():
        for run in reference_runs.get(model, {}).values():
            axis.plot(
                run["history"]["epoch"], run["history"]["validation_relative_l2"],
                color=color, alpha=0.22, linewidth=0.8,
            )
    for model, (label, color, linestyle) in NEW_MODELS.items():
        histories = [run["history"]["validation_relative_l2"] for run in new_runs[model].values()]
        length = max(len(value) for value in histories)
        matrix = np.full((len(histories), length), np.nan)
        for row, value in enumerate(histories):
            matrix[row, : len(value)] = value
        x = np.arange(1, length + 1)
        axis.plot(x, np.nanmean(matrix, axis=0), color=color, linewidth=2.4, label=label)
        axis.fill_between(x, np.nanmean(matrix, axis=0) - np.nanstd(matrix, axis=0), np.nanmean(matrix, axis=0) + np.nanstd(matrix, axis=0), color=color, alpha=0.12)
    for model, (label, color) in REFERENCE_MODELS.items():
        histories = [run["history"]["validation_relative_l2"] for run in reference_runs.get(model, {}).values()]
        if not histories:
            continue
        length = max(len(value) for value in histories)
        matrix = np.full((len(histories), length), np.nan)
        for row, value in enumerate(histories):
            matrix[row, : len(value)] = value
        x = np.arange(1, length + 1)
        axis.plot(x, np.nanmean(matrix, axis=0), color=color, linewidth=1.7, linestyle="--", label=label)
    axis.set(xlabel="Epoch", ylabel="验证相对 L2", title="早期 H1 30k：等参数与全尺寸 DynamicTransolver 收敛对比")
    style(axis)
    axis.legend(frameon=False, fontsize=8.5)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def metric_rows(new_runs: dict[str, dict[int, dict]], reference_runs: dict[str, dict[int, dict]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model in NEW_MODELS:
        for seed, run in sorted(new_runs[model].items()):
            summary = run["summary"]
            rows.append({
                "group": "new_equalparam",
                "model": model,
                "seed": seed,
                "parameters": summary["parameters"],
                "geopt_init_mode": summary.get("geopt_init_mode"),
                "epochs_completed": summary["epochs_completed"],
                "best_epoch": summary["best_epoch"],
                "best_validation_relative_l2": summary["best_validation_relative_l2"],
                "test_one_step_relative_l2": summary["test_one_step"]["relative_l2_mean"],
                "test_rollout_relative_l2_mean": summary["test_rollout"]["relative_l2_mean"],
                "test_rollout_relative_l2_final": summary["test_rollout"]["relative_l2_final"],
                "inference_ms_mean": summary["test_rollout"]["inference_ms_mean"],
                "elapsed_minutes": summary["elapsed_seconds"] / 60,
            })
    for model in REFERENCE_MODELS:
        for seed, run in sorted(reference_runs.get(model, {}).items()):
            summary = run["summary"]
            rows.append({
                "group": "reference",
                "model": model,
                "seed": seed,
                "parameters": summary.get("parameters"),
                "geopt_init_mode": None,
                "epochs_completed": summary["epochs_completed"],
                "best_epoch": summary["best_epoch"],
                "best_validation_relative_l2": summary["best_validation_relative_l2"],
                "test_one_step_relative_l2": summary["test_one_step"]["relative_l2_mean"],
                "test_rollout_relative_l2_mean": summary["test_rollout"]["relative_l2_mean"],
                "test_rollout_relative_l2_final": summary["test_rollout"]["relative_l2_final"],
                "inference_ms_mean": summary["test_rollout"]["inference_ms_mean"],
                "elapsed_minutes": summary["elapsed_seconds"] / 60,
            })
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows: list[dict[str, object]], output: Path) -> None:
    def stats(model: str, key: str, digits: int = 4) -> str:
        values = np.asarray([float(row[key]) for row in rows if row["model"] == model])
        return f"{values.mean():.{digits}f} ± {values.std():.{digits}f}" if values.size else "-"

    lines = [
        "# H1 30k 等参数 DynamicTransolver 对比报告", "",
        "> 本报告比较参数匹配的小 DynamicTransolver 在早期 H1 数据上的 scratch 与截断 GeoPT 初始化，并把原全尺寸结果作为参考。", "",
        "## 协议", "",
        "- 数据：修复后的 cell-center H1 单轨迹，200 帧、30,000 固定欧拉点。",
        "- 划分：140 train transitions、25 validation、24 test，两个 5-transition buffer。",
        "- 等参数模型：hidden=64, layers=8, heads=4, slices=18, mlp_ratio=2，可训练参数 255,284。",
        "- 训练：最大 200 epochs，至少 120 epochs，patience 50，AdamW lr=2e-4，weight decay=0。",
        "- seeds：17、29、43。", "",
        "## 重要标注", "",
        "- `dynamic_geopt_truncated` 不是严格 GeoPT 迁移：GeoPT_8layers.pt 是 256/8/32 形状，无法直接加载到 64/4/18。",
        "- 本实验保留每个张量前 `target_size` 个通道/head/slice 作为前缀初始化，必须称作截断 GeoPT 衍生初始化。", "",
        "## 结果", "",
        "| 模型 | seeds | 参数 | 完成 epoch | best epoch | 验证 L2 | 单步测试 L2 | rollout 平均 L2 | 第24步 L2 | ms/step |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, (label, _color, _style) in NEW_MODELS.items():
        selected = [row for row in rows if row["model"] == model]
        lines.append(
            f"| {label} | {len(selected)} | {int(selected[0]['parameters'])} | "
            f"{stats(model, 'epochs_completed', 1)} | {stats(model, 'best_epoch', 1)} | "
            f"{stats(model, 'best_validation_relative_l2')} | {stats(model, 'test_one_step_relative_l2')} | "
            f"{stats(model, 'test_rollout_relative_l2_mean')} | {stats(model, 'test_rollout_relative_l2_final')} | "
            f"{stats(model, 'inference_ms_mean', 2)} |"
        )
    for model, (label, _color) in REFERENCE_MODELS.items():
        selected = [row for row in rows if row["model"] == model]
        parameters = selected[0]["parameters"] if selected else None
        lines.append(
            f"| {label} | {len(selected)} | {parameters if parameters is not None else '-'} | "
            f"{stats(model, 'epochs_completed', 1)} | {stats(model, 'best_epoch', 1)} | "
            f"{stats(model, 'best_validation_relative_l2')} | {stats(model, 'test_one_step_relative_l2')} | "
            f"{stats(model, 'test_rollout_relative_l2_mean')} | {stats(model, 'test_rollout_relative_l2_final')} | "
            f"{stats(model, 'inference_ms_mean', 2)} |"
        )
    lines += [
        "", "## 图表", "",
        "![收敛曲线](convergence_30k_equalparam.png)", "",
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_font()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    new_runs = {model: load_model(args.run_root, model) for model in NEW_MODELS}
    reference_runs = {model: load_model(args.reference_root, model) for model in REFERENCE_MODELS}
    if not all(len(new_runs[model]) == 3 for model in NEW_MODELS):
        raise RuntimeError("both equal-parameter arms need all three seeds")
    rows = metric_rows(new_runs, reference_runs)
    write_csv(args.output_dir / "per_seed_metrics_equalparam.csv", rows)
    convergence_plot(new_runs, reference_runs, args.output_dir / "convergence_30k_equalparam.png")
    write_report(rows, args.output_dir / "H1_30K_EQUALPARAM_REPORT_ZH.md")
    print(json.dumps({"completed_runs": len(rows), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
