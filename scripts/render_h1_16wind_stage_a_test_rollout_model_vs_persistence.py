#!/usr/bin/env python3
"""Overlay persistence per-step loss onto existing model rollout data.

Uses the already-computed Stage A pilot test evaluations
(per_step_mse of model and persistence full-cycle rollouts on the 4 test
winds). No checkpoint is re-run.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
PILOT_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_full_training_multistage_v1/pilot"
)
FORMAL_ROOT = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_full_training_multistage_v1/runs"
)
OUTPUT = ROOT / "docs/figures/h1_16wind_stage_a_3000update_20260818"
MODELS = {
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


def load_evaluation(model: str) -> dict:
    root = PILOT_ROOT if model in ("dynamic_geopt", "dynamic_scratch") else FORMAL_ROOT
    path = root / model / "seed_17" / "stage_a_test_evaluation.json"
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(rows: list[dict]) -> None:
    path = OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_per_step.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    configure_font()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payloads = {model: load_evaluation(model) for model in MODELS}
    winds = [t["trajectory_id"] for t in payloads["dynamic_geopt"]["test_full_cycle_rollout"]["trajectories"]]
    steps = np.arange(1, 200)

    model_curves: dict[str, np.ndarray] = {}
    persistence_curves: np.ndarray | None = None
    csv_rows: list[dict] = []
    for model, payload in payloads.items():
        test = payload["test_full_cycle_rollout"]["trajectories"]
        pers = payload["persistence_full_cycle_rollout"]["trajectories"]
        curves = np.stack([np.asarray(t["per_step_mse"]) for t in test])
        pers_curves = np.stack([np.asarray(t["per_step_mse"]) for t in pers])
        model_curves[model] = curves
        persistence_curves = pers_curves
        for index, trajectory_id in enumerate(winds):
            for step in steps:
                csv_rows.append(
                    {
                        "model": model,
                        "trajectory_id": trajectory_id,
                        "rollout_step": int(step),
                        "model_per_step_mse": float(curves[index, step - 1]),
                        "persistence_per_step_mse": float(pers_curves[index, step - 1]),
                    }
                )
    write_csv(csv_rows)

    # Main figure: mean +/- std over the 4 test winds, one panel per model.
    figure, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), constrained_layout=True, sharey=True)
    for axis, (model, (label, color)) in zip(axes.flat, MODELS.items()):
        curves = model_curves[model]
        assert persistence_curves is not None
        axis.plot(steps, curves.mean(axis=0), color=color, linewidth=2.2, label=label)
        axis.fill_between(
            steps, curves.mean(axis=0) - curves.std(axis=0),
            curves.mean(axis=0) + curves.std(axis=0),
            color=color, alpha=0.12, linewidth=0,
        )
        axis.plot(
            steps, persistence_curves.mean(axis=0), color=PERSISTENCE_COLOR,
            linestyle="--", linewidth=1.8, label="persistence（第一帧作为后续输出）",
        )
        axis.fill_between(
            steps,
            persistence_curves.mean(axis=0) - persistence_curves.std(axis=0),
            persistence_curves.mean(axis=0) + persistence_curves.std(axis=0),
            color=PERSISTENCE_COLOR, alpha=0.08, linewidth=0,
        )
        axis.set_title(label, fontweight="bold")
        axis.set_xlabel("rollout step")
        axis.set_yscale("log")
        axis.legend(frameon=False, fontsize=8.5)
        style(axis)
    axes.flat[0].set_ylabel("weighted masked MSE（归一化状态空间）")
    figure.suptitle(
        "Stage A（3000 updates，seed 17）test 199-step rollout：模型 vs persistence 逐步绝对 loss\n"
        "4 条 test 风况（u3/u7 × yaw ±10°）mean ± std；数据来自既有 pilot test evaluation，未重跑 checkpoint",
        fontsize=13, fontweight="bold",
    )
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_zh.png",
                   dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_zh.pdf",
                   bbox_inches="tight")
    plt.close(figure)

    # First-30-step linear-scale version with fixed coordinates.
    first_steps = np.arange(1, 31)
    y_limits = (0.0, 1.15)
    figure, axes = plt.subplots(2, 2, figsize=(15.0, 10.2), constrained_layout=True, sharey=True)
    for axis, (model, (label, color)) in zip(axes.flat, MODELS.items()):
        curves = model_curves[model][:, :30]
        pers_curves = persistence_curves[:, :30]
        axis.plot(first_steps, curves.mean(axis=0), color=color, linewidth=2.4, label=label)
        axis.fill_between(
            first_steps, curves.mean(axis=0) - curves.std(axis=0),
            curves.mean(axis=0) + curves.std(axis=0),
            color=color, alpha=0.12, linewidth=0,
        )
        axis.plot(
            first_steps, pers_curves.mean(axis=0), color=PERSISTENCE_COLOR,
            linestyle="--", linewidth=1.8, label="persistence（第一帧作为后续输出）",
        )
        axis.fill_between(
            first_steps,
            pers_curves.mean(axis=0) - pers_curves.std(axis=0),
            pers_curves.mean(axis=0) + pers_curves.std(axis=0),
            color=PERSISTENCE_COLOR, alpha=0.08, linewidth=0,
        )
        axis.set_title(label, fontweight="bold")
        axis.set_xlabel("rollout step")
        axis.set_ylim(*y_limits)
        axis.set_xticks(np.arange(0, 31, 5))
        axis.legend(frameon=False, fontsize=8.5)
        style(axis)
    axes.flat[0].set_ylabel("weighted masked MSE（线性坐标）")
    figure.suptitle(
        "Stage A（3000 updates，seed 17）test rollout 前 30 帧：模型 vs persistence（固定线性坐标）\n"
        "4 条 test 风况 mean ± std；数据来自既有 pilot test evaluation",
        fontsize=13, fontweight="bold",
    )
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_first30_linear_zh.png",
                   dpi=220, bbox_inches="tight")
    figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_first30_linear_zh.pdf",
                   bbox_inches="tight")
    plt.close(figure)

    wind_figure, wind_axes = plt.subplots(
        len(MODELS), len(winds), figsize=(18.0, 13.0), constrained_layout=True, sharey=True
    )
    for row, (model, (label, color)) in enumerate(MODELS.items()):
        curves = model_curves[model][:, :30]
        pers_curves = persistence_curves[:, :30]
        for column, (trajectory_id, curve) in enumerate(zip(winds, curves)):
            axis = wind_axes[row, column]
            axis.plot(first_steps, curve, color=color, linewidth=1.8, label=label)
            axis.plot(
                first_steps, pers_curves[column], color=PERSISTENCE_COLOR,
                linestyle="--", linewidth=1.4, label="persistence",
            )
            axis.set_title(trajectory_id, fontsize=10)
            axis.set_ylim(*y_limits)
            axis.set_xticks(np.arange(0, 31, 10))
            style(axis)
            if column == 0:
                axis.set_ylabel("weighted MSE（线性）")
            if row == 0 and column == 0:
                axis.legend(frameon=False, fontsize=8)
            if row == len(MODELS) - 1:
                axis.set_xlabel("rollout step")
    wind_figure.suptitle(
        "Stage A（3000 updates，seed 17）test rollout 前 30 帧：模型 vs persistence（分风况，固定线性坐标）",
        fontsize=13, fontweight="bold",
    )
    wind_figure.savefig(
        OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_first30_linear_by_wind_zh.png",
        dpi=180, bbox_inches="tight",
    )
    wind_figure.savefig(
        OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_first30_linear_by_wind_zh.pdf",
        bbox_inches="tight",
    )
    plt.close(wind_figure)

    # Per-wind figure: rows = models, columns = test winds.
    wind_figure, wind_axes = plt.subplots(
        len(MODELS), len(winds), figsize=(18.0, 7.6), constrained_layout=True, sharey=True
    )
    for row, (model, (label, color)) in enumerate(MODELS.items()):
        curves = model_curves[model]
        for column, (trajectory_id, curve) in enumerate(zip(winds, curves)):
            axis = wind_axes[row, column]
            axis.plot(steps, curve, color=color, linewidth=1.8, label=label)
            axis.plot(
                steps, persistence_curves[column], color=PERSISTENCE_COLOR,
                linestyle="--", linewidth=1.4, label="persistence",
            )
            axis.set_title(trajectory_id, fontsize=10)
            axis.set_yscale("log")
            style(axis)
            if column == 0:
                axis.set_ylabel("weighted MSE（log）")
            if row == 0 and column == 0:
                axis.legend(frameon=False, fontsize=8)
            if row == len(MODELS) - 1:
                axis.set_xlabel("rollout step")
    wind_figure.suptitle(
        "Stage A（3000 updates，seed 17）test rollout：模型 vs persistence 逐步绝对 loss（分风况）",
        fontsize=13, fontweight="bold",
    )
    wind_figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_by_wind_zh.png",
                        dpi=180, bbox_inches="tight")
    wind_figure.savefig(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_by_wind_zh.pdf",
                        bbox_inches="tight")
    plt.close(wind_figure)

    manifest_path = OUTPUT / "stage_a_3000update_manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        figures = payload.setdefault("figures", [])
        for name in (
            "stage_a_3000update_test_rollout_model_vs_persistence_zh.png",
            "stage_a_3000update_test_rollout_model_vs_persistence_by_wind_zh.png",
            "stage_a_3000update_test_rollout_model_vs_persistence_first30_linear_zh.png",
            "stage_a_3000update_test_rollout_model_vs_persistence_first30_linear_by_wind_zh.png",
        ):
            if name not in figures:
                figures.append(name)
        figures.sort()
        payload.setdefault("test_rollout_overlay", {}).update(
            {
                "source": "stage_a_test_evaluation.json (four models, seed 17, formal 3000-update runs)",
                "test_winds": winds,
                "per_step_mse_mean_model_geopt": float(model_curves["dynamic_geopt"].mean(axis=0)[-1]),
                "per_step_mse_mean_model_scratch": float(model_curves["dynamic_scratch"].mean(axis=0)[-1]),
                "per_step_mse_mean_model_mgn": float(model_curves["mgn_knn"].mean(axis=0)[-1]),
                "per_step_mse_mean_model_sdf": float(model_curves["sdf_gns"].mean(axis=0)[-1]),
                "per_step_mse_mean_persistence": float(persistence_curves.mean(axis=0)[-1]),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "figures": [
                    str(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_zh.png"),
                    str(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_by_wind_zh.png"),
                ],
                "csv": str(OUTPUT / "stage_a_3000update_test_rollout_model_vs_persistence_per_step.csv"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
