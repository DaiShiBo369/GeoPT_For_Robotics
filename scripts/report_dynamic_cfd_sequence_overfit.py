from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")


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


def main() -> None:
    args = parse_args()
    runs = [read_run(value) for value in args.run]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    winner = min(runs, key=selection_key)
    rows = []
    for run in runs:
        summary = run["summary"]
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
