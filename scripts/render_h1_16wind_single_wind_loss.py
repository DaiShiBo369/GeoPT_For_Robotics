#!/usr/bin/env python3
"""Render the completed H1 16-wind histories in the earlier single-wind style."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D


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
        default=ROOT / "docs/figures/h1_16wind_single_wind_style_20260816",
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


def read_history(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty history: {path}")

    def numeric(key: str) -> np.ndarray:
        return np.asarray([
            np.nan if row[key] in ("", "None") else float(row[key])
            for row in rows
        ], dtype=np.float64)

    return {
        "epoch": numeric("epoch"),
        "train_loss": numeric("train_loss"),
        "validation_rollout_relative_l2": numeric("validation_rollout_relative_l2"),
        "cumulative_seconds": numeric("cumulative_seconds"),
    }


def load_budget(budget: int) -> dict[str, dict[int, dict]]:
    root = RUN_ROOTS[budget]
    runs: dict[str, dict[int, dict]] = {}
    for model in MODELS:
        runs[model] = {}
        for seed in SEEDS:
            directory = root / "runs" / model / f"seed_{seed}"
            history_path = directory / "epoch_history.csv"
            summary_path = directory / "summary.json"
            if not history_path.is_file() or not summary_path.is_file():
                raise FileNotFoundError(f"missing completed run: {directory}")
            history = read_history(history_path)
            if len(history["epoch"]) != budget:
                raise ValueError(
                    f"expected {budget} epochs in {history_path}, got {len(history['epoch'])}"
                )
            runs[model][seed] = {
                "history": history,
                "summary": json.loads(summary_path.read_text(encoding="utf-8")),
            }
    return runs


def style_axis(axis: plt.Axes) -> None:
    axis.grid(color="#D7DDE5", linewidth=0.65, alpha=0.75)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9)


def plot_training(axis: plt.Axes, runs: dict[str, dict[int, dict]]) -> None:
    for model, (_, color) in MODELS.items():
        histories = [runs[model][seed]["history"] for seed in SEEDS]
        for history in histories:
            axis.plot(
                history["epoch"], history["train_loss"],
                color=color, linewidth=0.65, alpha=0.18,
            )
    for model, (label, color) in MODELS.items():
        histories = [runs[model][seed]["history"] for seed in SEEDS]
        matrix = np.stack([history["train_loss"] for history in histories])
        epochs = histories[0]["epoch"]
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        positive_floor = matrix[matrix > 0].min() * 0.8
        axis.plot(epochs, mean, color=color, linewidth=2.0, label=label)
        axis.fill_between(
            epochs, np.maximum(mean - std, positive_floor), mean + std,
            color=color, alpha=0.10, linewidth=0,
        )
    axis.set_title("训练集加权均方误差", fontweight="bold")
    axis.set_xlabel("训练轮次（epoch）")
    axis.set_ylabel("训练损失（MSE）")
    axis.set_yscale("log")
    style_axis(axis)


def validation_points(history: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(history["validation_rollout_relative_l2"])
    return history["epoch"][valid], history["validation_rollout_relative_l2"][valid]


def plot_validation(axis: plt.Axes, runs: dict[str, dict[int, dict]]) -> None:
    validation_by_model = {}
    for model, (_, color) in MODELS.items():
        series = [validation_points(runs[model][seed]["history"]) for seed in SEEDS]
        epochs = series[0][0]
        if any(not np.array_equal(current_epochs, epochs) for current_epochs, _ in series[1:]):
            raise ValueError(f"validation epochs differ across seeds for {model}")
        validation_by_model[model] = series
        for current_epochs, values in series:
            axis.plot(current_epochs, values, color=color, linewidth=1.0, alpha=0.28)
    for model, (label, color) in MODELS.items():
        series = validation_by_model[model]
        epochs = series[0][0]
        matrix = np.stack([values for _, values in series])
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0)
        axis.plot(epochs, mean, color=color, linewidth=2.2, label=label)
        axis.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        for seed, (current_epochs, values) in zip(SEEDS, series):
            best_epoch = int(runs[model][seed]["summary"]["best_epoch"])
            matches = np.flatnonzero(current_epochs == best_epoch)
            if matches.size != 1:
                raise ValueError(f"best epoch {best_epoch} is not a validation point for {model}, seed {seed}")
            axis.scatter(
                best_epoch, values[matches[0]], color=color,
                edgecolor="white", linewidth=0.6, s=30, zorder=5,
            )
    axis.set_title("留出风况 25 步自回归验证误差", fontweight="bold")
    axis.set_xlabel("训练轮次（epoch）")
    axis.set_ylabel("验证集相对 L2")
    style_axis(axis)


def add_legend(figure: plt.Figure, axis: plt.Axes, y: float) -> None:
    handles, labels = axis.get_legend_handles_labels()
    marker = Line2D(
        [], [], color="#42484F", marker="o", markerfacecolor="#42484F",
        markeredgecolor="white", linewidth=0, markersize=6, label="各 seed 最佳 checkpoint",
    )
    figure.legend(
        handles + [marker], labels + [marker.get_label()],
        loc="lower center", bbox_to_anchor=(0.5, y), ncol=5,
        frameon=False, fontsize=8.8,
    )


def make_budget_figure(budget: int, runs: dict[str, dict[int, dict]], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.25))
    figure.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.25, wspace=0.20)
    plot_training(axes[0], runs)
    plot_validation(axes[1], runs)
    add_legend(figure, axes[1], 0.06)
    figure.suptitle(
        f"H1 16 风况全点数实验：{budget} 次优化更新\n"
        "细线为各随机种子，粗线为三种子均值，阴影为 ±1 标准差",
        fontsize=14.5, fontweight="bold", y=0.97,
    )
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def make_combined_figure(
    all_runs: dict[int, dict[str, dict[int, dict]]], output: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.3))
    figure.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.15, hspace=0.34, wspace=0.20)
    for row, budget in enumerate((500, 1500)):
        plot_training(axes[row, 0], all_runs[budget])
        plot_validation(axes[row, 1], all_runs[budget])
        axes[row, 0].text(
            0.02, 0.95, f"{budget} updates", transform=axes[row, 0].transAxes,
            ha="left", va="top", fontsize=10, fontweight="bold",
        )
    add_legend(figure, axes[0, 1], 0.035)
    figure.suptitle(
        "H1 16 风况全点数实验：训练损失与验证误差",
        fontsize=15.5, fontweight="bold", y=0.975,
    )
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    all_runs = {budget: load_budget(budget) for budget in RUN_ROOTS}
    for budget, runs in all_runs.items():
        make_budget_figure(
            budget, runs, args.output_dir / f"{budget}_update_loss_curves_zh",
        )
    make_combined_figure(all_runs, args.output_dir / "combined_loss_curves_zh")
    manifest = {
        "generated_by": str(Path(__file__).resolve()),
        "sources": {str(budget): str(path) for budget, path in RUN_ROOTS.items()},
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "plot_contract": {
            "training": "train_loss at every optimizer update",
            "validation": "validation_rollout_relative_l2 at actual validation epochs only",
            "lines": "individual seeds plus mean and population standard deviation",
            "best_checkpoint_markers": True,
            "ppt_assets_included": False,
        },
        "outputs": [str(path) for path in sorted(args.output_dir.glob("*.png"))],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
