#!/usr/bin/env python3
"""Render Stage A pilot test rollout loss curves."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
FONT_CANDIDATES = (
    ROOT / "docs/assets/fonts/NotoSansCJKsc-Regular.otf",
    Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/docs/assets/fonts/NotoSansCJKsc-Regular.otf"),
)
DEFAULT_EVAL = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_full_training_multistage_v1/pilot/dynamic_geopt/seed_17/stage_a_test_evaluation.json"
)
DEFAULT_OUTPUT = ROOT / "docs/figures/h1_16wind_multistage_pilot_20260817/stage_a_test_rollout_curves_zh.png"


def configure_font() -> None:
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("NotoSansCJKsc-Regular.otf was not found")
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_font()
    payload = json.loads(args.evaluation.read_text(encoding="utf-8"))
    test_curves = np.asarray(
        [row["per_step_relative_l2"] for row in payload["test_full_cycle_rollout"]["trajectories"]],
        dtype=np.float64,
    )
    persistence_curves = np.asarray(
        [row["per_step_relative_l2"] for row in payload["persistence_full_cycle_rollout"]["trajectories"]],
        dtype=np.float64,
    )
    wind_ids = [row["trajectory_id"] for row in payload["test_full_cycle_rollout"]["trajectories"]]

    steps = np.arange(1, test_curves.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(11.5, 5.4), constrained_layout=True)
    test_mean = test_curves.mean(axis=0)
    test_std = test_curves.std(axis=0)
    persistence_mean = persistence_curves.mean(axis=0)
    persistence_std = persistence_curves.std(axis=0)
    ax.plot(steps, test_mean, color="#D55E00", linewidth=2.2, label="DynamicTransolver + GeoPT")
    ax.fill_between(steps, test_mean - test_std, test_mean + test_std, color="#D55E00", alpha=0.12, linewidth=0)
    ax.plot(steps, persistence_mean, color="#42484F", linewidth=1.8, linestyle="--", label="Persistence")
    ax.fill_between(steps, persistence_mean - persistence_std, persistence_mean + persistence_std, color="#42484F", alpha=0.08, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("relative L2")
    ax.set_title("Stage A pilot test rollout loss curve (4 test winds mean ± std)")
    ax.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(fig)

    single_dir = args.output.with_suffix("")
    single_dir = single_dir.parent / f"{single_dir.name}_single_winds"
    single_dir.mkdir(parents=True, exist_ok=True)
    for trajectory_id, test_curve, persistence_curve in zip(wind_ids, test_curves, persistence_curves):
        fig, ax = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
        ax.plot(steps, test_curve, color="#D55E00", linewidth=2.2, label="DynamicTransolver + GeoPT")
        ax.plot(steps, persistence_curve, color="#42484F", linewidth=1.8, linestyle="--", label="Persistence")
        ax.set_yscale("log")
        ax.set_xlabel("rollout step")
        ax.set_ylabel("relative L2")
        ax.set_title(f"Stage A pilot test rollout: {trajectory_id}")
        ax.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        out = single_dir / f"{trajectory_id}_test_rollout_curves_zh.png"
        fig.savefig(out, dpi=220, bbox_inches="tight")
        plt.close(fig)

    print(json.dumps({"output": str(args.output), "single_wind_dir": str(single_dir)}, indent=2))


if __name__ == "__main__":
    main()
