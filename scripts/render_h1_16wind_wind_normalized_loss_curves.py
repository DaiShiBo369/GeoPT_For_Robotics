#!/usr/bin/env python3
"""Render wind-normalized-loss histories in the established 1500-update figure style."""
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
NORM_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_fullpoint_1500update_wind_normalized_loss_v1"
)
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
        default=ROOT / "docs/figures/h1_16wind_normloss_results_20260817",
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
        "train_loss_raw": numeric("train_loss_raw"),
        "train_loss_balanced": numeric("train_loss_balanced"),
        "validation_rollout_relative_l2": numeric("validation_rollout_relative_l2"),
    }


def load_runs() -> dict[str, dict[int, dict]]:
    runs: dict[str, dict[int, dict]] = {}
    for model in MODELS:
        runs[model] = {}
        for seed in SEEDS:
            directory = NORM_ROOT / "runs" / model / f"seed_{seed}"
            history_path = directory / "epoch_history.csv"
            summary_path = directory / "summary.json"
            if not history_path.is_file() or not summary_path.is_file():
                raise FileNotFoundError(f"missing completed run: {directory}")
            history = read_history(history_path)
            if len(history["epoch"]) != 1500:
                raise ValueError(f"expected 1500 epochs in {history_path}")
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
                history["epoch"], history["train_loss_raw"],
                color=color, linewidth=0.65, alpha=0.18,
            )
            axis.plot(
                history["epoch"], history["train_loss_balanced"],
                color=color, linewidth=0.65, alpha=0.08, linestyle="--",
            )
    for model, (label, color) in MODELS.items():
        histories = [runs[model][seed]["history"] for seed in SEEDS]
        epochs = histories[0]["epoch"]
        raw_matrix = np.stack([history["train_loss_raw"] for history in histories])
        balanced_matrix = np.stack([history["train_loss_balanced"] for history in histories])
        raw_mean = raw_matrix.mean(axis=0)
        raw_std = raw_matrix.std(axis=0)
        balanced_mean = balanced_matrix.mean(axis=0)
        positive_floor = raw_matrix[raw_matrix > 0].min() * 0.8
        axis.plot(epochs, raw_mean, color=color, linewidth=2.0, label=label)
        axis.fill_between(
            epochs, np.maximum(raw_mean - raw_std, positive_floor),
            raw_mean + raw_std, color=color, alpha=0.10, linewidth=0,
        )
        axis.plot(epochs, balanced_mean, color=color, linewidth=1.8, linestyle="--", alpha=0.85)
    axis.set_title("训练集加权均方误差（实线 raw，虚线 balanced）", fontweight="bold")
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
    raw_handle = Line2D([], [], color="#42484F", linewidth=2.0, label="raw 均值")
    balanced_handle = Line2D(
        [], [], color="#42484F", linewidth=2.0, linestyle="--", label="balanced 均值",
    )
    marker = Line2D(
        [], [], color="#42484F", marker="o", markerfacecolor="#42484F",
        markeredgecolor="white", linewidth=0, markersize=6, label="各 seed 最佳 checkpoint",
    )
    figure.legend(
        handles + [raw_handle, balanced_handle, marker],
        labels + [raw_handle.get_label(), balanced_handle.get_label(), marker.get_label()],
        loc="lower center", bbox_to_anchor=(0.5, y), ncol=7,
        frameon=False, fontsize=8.4,
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    runs = load_runs()
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.25))
    figure.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.25, wspace=0.20)
    plot_training(axes[0], runs)
    plot_validation(axes[1], runs)
    add_legend(figure, axes[1], 0.06)
    figure.suptitle(
        "H1 16 风况：风况归一化 loss 实验，1500 次优化更新\n"
        "细线为各随机种子，粗线为三种子均值，阴影为 ±1 标准差",
        fontsize=14.5, fontweight="bold", y=0.97,
    )
    output = args.output_dir / "1500_update_wind_normalized_loss_curves_zh"
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    manifest = {
        "generated_by": str(Path(__file__).resolve()),
        "source_root": str(NORM_ROOT),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "plot_contract": {
            "training": "train_loss_raw and train_loss_balanced at every optimizer update",
            "validation": "validation_rollout_relative_l2 at actual validation epochs only",
            "lines": "individual seeds plus mean and population standard deviation",
            "best_checkpoint_markers": True,
        },
        "outputs": [str(output.with_suffix(".png")), str(output.with_suffix(".pdf"))],
    }
    (args.output_dir / "wind_normalized_loss_curves_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
