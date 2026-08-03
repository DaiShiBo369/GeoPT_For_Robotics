from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare complete-sequence diagnostic overfit runs")
    parser.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIRECTORY")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_run(value: str) -> dict:
    if "=" not in value:
        raise ValueError("--run must use LABEL=RUN_DIRECTORY")
    label, raw_path = value.split("=", 1)
    path = Path(raw_path).resolve()
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    with (path / "teacher_epoch_history.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    return {"label": label, "path": path, "summary": summary, "history": history}


def selection_key(run: dict) -> tuple:
    summary = run["summary"]
    passed = summary["status"] == "passed"
    rollout = summary["rollout"]
    teacher = summary["teacher_forced"]
    return (
        0 if passed else 1,
        float(rollout["relative_l2_mean"]),
        float(rollout["relative_l2_final"]),
        float(teacher["relative_l2_mean"]),
    )


def plot_prediction_diagnostics(run: dict, output_dir: Path) -> dict:
    prediction_path = run["path"] / "rollout_predictions.h5"
    manifest = json.loads((run["path"] / "run_manifest.json").read_text(encoding="utf-8"))
    source_path = Path(manifest["hdf5"])
    with h5py.File(prediction_path, "r") as prediction, h5py.File(source_path, "r") as source:
        predicted = np.asarray(prediction["prediction_raw"])
        target = np.asarray(prediction["target_raw"])
        active = np.asarray(prediction["active_mask"]).astype(bool)
        indices = np.asarray(prediction["point_indices"], dtype=np.int64)
        points = np.asarray(source["points_world_m"])[indices]
        times = np.asarray(prediction["times"])
    rmse = np.full((predicted.shape[0], predicted.shape[2]), np.nan)
    for frame in range(predicted.shape[0]):
        if np.any(active[frame]):
            rmse[frame] = np.sqrt(np.mean(np.square(predicted[frame, active[frame]] - target[frame, active[frame]]), axis=0))
    fig, axis = plt.subplots(figsize=(9.2, 4.0), constrained_layout=True)
    image = axis.imshow(rmse[1:].T, aspect="auto", origin="lower", extent=(times[1], times[-1], -.5, 3.5), cmap="magma")
    axis.set_yticks(range(4), ["Ux", "Uy", "Uz", "p"]); axis.set_xlabel("Time [s]"); axis.set_ylabel("Channel")
    fig.colorbar(image, ax=axis, label="Physical RMSE"); fig.savefig(output_dir / f"{run['label']}_time_channel_rmse.png", dpi=220); plt.close(fig)

    requested = [0.25, 0.50, 0.58, 0.75, 1.00]
    for requested_time in requested:
        frame = int(np.argmin(np.abs(times - requested_time)))
        mask = active[frame]
        target_speed = np.linalg.norm(target[frame, :, :3], axis=1)
        predicted_speed = np.linalg.norm(predicted[frame, :, :3], axis=1)
        error = np.abs(predicted_speed - target_speed)
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0), constrained_layout=True, sharex=True, sharey=True)
        common_max = float(np.percentile(np.concatenate((target_speed[mask], predicted_speed[mask])), 99))
        for axis, values, title, vmax in (
            (axes[0], target_speed, "CFD |U|", common_max),
            (axes[1], predicted_speed, "Prediction |U|", common_max),
            (axes[2], error, "Absolute error", float(np.percentile(error[mask], 99))),
        ):
            scatter = axis.scatter(points[mask, 0], points[mask, 2], c=values[mask], s=2, cmap="viridis", vmin=0, vmax=max(vmax, 1e-12), rasterized=True)
            axis.set_title(title); axis.set_xlabel("x [m]"); axis.set_aspect("equal", adjustable="box"); fig.colorbar(scatter, ax=axis, shrink=.78)
        axes[0].set_ylabel("z [m]"); fig.suptitle(f"{run['label']} at t={times[frame]:.3f} s")
        fig.savefig(output_dir / f"{run['label']}_error_map_t{int(round(times[frame]*1000)):04d}ms.png", dpi=220); plt.close(fig)
    return {"channel_rmse_mean": np.nanmean(rmse[1:], axis=0).tolist(), "frames": int(predicted.shape[0])}


def main() -> None:
    args = parse_args()
    runs = [read_run(value) for value in args.run]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    winner = min(runs, key=selection_key)
    rows = []
    for run in runs:
        summary = run["summary"]
        diagnostics = plot_prediction_diagnostics(run, args.output_dir)
        rows.append(
            {
                "label": run["label"],
                "path": str(run["path"]),
                "status": summary["status"],
                "points": summary["points"],
                "epochs": summary["epochs_completed"],
                "one_step_mean": summary["teacher_forced"]["relative_l2_mean"],
                "one_step_p95": summary["teacher_forced"]["relative_l2_p95"],
                "rollout_mean": summary["rollout"]["relative_l2_mean"],
                "rollout_p95": summary["rollout"]["relative_l2_p95"],
                "rollout_final": summary["rollout"]["relative_l2_final"],
                "inference_mean_ms": summary["single_frame_inference"]["latency_ms"]["mean"],
                "training_peak_mib": summary["training_memory"].get("peak_allocated_mib"),
                "channel_rmse_mean": diagnostics["channel_rmse_mean"],
            }
        )
    selection = {"winner": winner["label"], "criterion": "pass, rollout mean, rollout final, one-step mean", "runs": rows}
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), constrained_layout=True)
    for run in runs:
        epochs = [int(row["epoch"]) for row in run["history"]]
        values = [float(row["relative_l2_mean"]) for row in run["history"]]
        axes[0].plot(epochs, values, label=run["label"])
        times = range(1, len(run["summary"]["rollout"]["per_step_relative_l2"]) + 1)
        axes[1].plot(times, run["summary"]["rollout"]["per_step_relative_l2"], label=run["label"])
    axes[0].set_yscale("log"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Teacher-forced relative L2")
    axes[1].set_yscale("log"); axes[1].set_xlabel("Rollout step"); axes[1].set_ylabel("Autoregressive relative L2")
    for axis in axes: axis.grid(alpha=.25); axis.legend(frameon=False)
    fig.savefig(args.output_dir / "initialization_comparison.png", dpi=220); plt.close(fig)

    lines = ["# H1 200 帧 DynamicTransolver 过拟合对比", "", "全部结果均为 legacy diagnostic 训练集内指标。", "",
             "| 运行 | 点数 | 状态 | epochs | 一步均值 | rollout 均值 | rollout 最终 | 推理均值 ms |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['label']} | {row['points']} | {row['status']} | {row['epochs']} | {row['one_step_mean']:.6f} | {row['rollout_mean']:.6f} | {row['rollout_final']:.6f} | {row['inference_mean_ms']:.3f} |")
    lines.extend(["", f"按预注册规则选择：**{winner['label']}**。", "",
                  "该选择只决定 30000 点确认实验使用哪种初始化，不构成泛化结论。", ""])
    (args.output_dir / "SEQUENCE_OVERFIT_COMPARISON_ZH.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
