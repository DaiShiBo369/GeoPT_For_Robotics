#!/usr/bin/env python3
"""Line charts directly from the per-step model-vs-persistence CSV."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
OUTPUT = ROOT / "docs/figures/h1_16wind_stage_a_3000update_20260818"
CSV_PATH = OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_per_step.csv"
WINDS = ["h1_u3_yaw_m10", "h1_u3_yaw_p10", "h1_u7_yaw_m10", "h1_u7_yaw_p10"]
LINES = {
    "dynamic_geopt": ("DynamicTransolver+GeoPT", "#D55E00"),
    "dynamic_scratch": ("DynamicTransolver scratch", "#CC79A7"),
    "mgn_knn": ("MGN-kNN", "#0072B2"),
    "sdf_gns": ("SDF-GNS", "#009E73"),
}
PERSISTENCE_COLOR = "#42484F"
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


def load_csv() -> dict[str, dict[str, dict[int, tuple[float, float]]]]:
    data: dict[str, dict[str, dict[int, tuple[float, float]]]] = {
        model: {} for model in LINES
    }
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            step = int(row["rollout_step"])
            data[row["model"]].setdefault(row["trajectory_id"], {})[step] = (
                float(row["model_per_step_mse"]),
                float(row["persistence_per_step_mse"]),
            )
    return data


def draw_panel(
    axis: plt.Axes,
    data: dict[str, dict[str, dict[int, tuple[float, float]]]],
    wind: str,
    steps: np.ndarray,
    y_limits: tuple[float, float],
) -> None:
    for model, (label, color) in LINES.items():
        values = np.asarray([data[model][wind][step][0] for step in steps])
        axis.plot(steps, values, color=color, linewidth=1.9, label=label)
    persistence = np.asarray([data["dynamic_geopt"][wind][step][1] for step in steps])
    axis.plot(
        steps, persistence, color=PERSISTENCE_COLOR, linestyle="--",
        linewidth=1.6, label="persistence（第一帧作为后续输出）",
    )
    axis.set_title(wind, fontsize=11)
    axis.set_ylim(*y_limits)
    axis.set_xticks(np.arange(steps[0], steps[-1] + 1, max(5, len(steps) // 8)))
    style(axis)


def main() -> None:
    configure_font()
    data = load_csv()

    # Figure 1: first 30 frames, fixed linear coordinates.
    steps = np.arange(1, 31)
    figure, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), constrained_layout=True, sharex=True, sharey=True)
    for axis, wind in zip(axes.flat, WINDS):
        draw_panel(axis, data, wind, steps, (0.0, 1.15))
        if axis in (axes[0, 0],):
            axis.legend(frameon=False, fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("rollout step")
    for axis in axes[:, 0]:
        axis.set_ylabel("weighted masked MSE（线性坐标）")
    figure.suptitle(
        "Stage A（3000 updates，seed 17）test rollout 前 30 帧：模型 vs persistence 折线图（固定线性坐标）",
        fontsize=13.5, fontweight="bold",
    )
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_csv_lines_first30_linear_zh.png",
                   dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_csv_lines_first30_linear_zh.pdf",
                   bbox_inches="tight")
    plt.close(figure)

    # Figure 2: full 199 steps, linear coordinates.
    steps = np.arange(1, 200)
    figure, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), constrained_layout=True, sharex=True, sharey=True)
    for axis, wind in zip(axes.flat, WINDS):
        draw_panel(axis, data, wind, steps, (0.0, 2.0))
        if axis in (axes[0, 0],):
            axis.legend(frameon=False, fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("rollout step")
    for axis in axes[:, 0]:
        axis.set_ylabel("weighted masked MSE（线性坐标）")
    figure.suptitle(
        "Stage A（3000 updates，seed 17）test rollout 全 199 帧：模型 vs persistence 折线图（固定线性坐标）",
        fontsize=13.5, fontweight="bold",
    )
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_csv_lines_full199_linear_zh.png",
                   dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_csv_lines_full199_linear_zh.pdf",
                   bbox_inches="tight")
    plt.close(figure)

    manifest_path = OUTPUT / "stage_a_3000update_manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        figures = payload.setdefault("figures", [])
        for name in (
            "stage_a_3000update_test_rollout_csv_lines_first30_linear_zh.png",
            "stage_a_3000update_test_rollout_csv_lines_full199_linear_zh.png",
        ):
            if name not in figures:
                figures.append(name)
        figures.sort()
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("line charts written")


if __name__ == "__main__":
    main()
