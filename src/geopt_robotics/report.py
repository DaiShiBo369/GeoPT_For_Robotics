from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def build_report(config: dict) -> Path:
    from .visualize import visualize_all

    metrics_root = Path(config["run_root"]) / "metrics"
    rows = []
    for path in sorted(metrics_root.glob("*/*/seed_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"task": payload["task"], "initialization": payload["initialization"],
                     "seed": payload["seed"], "relative_l2": payload["mean_relative_l2"],
                     "inference_seconds": float(np.mean([case["inference_seconds"] for case in payload["cases"]]))})
    if not rows:
        raise RuntimeError(f"No evaluation metrics found under {metrics_root}")
    seed_count = len({row["seed"] for row in rows})
    lines = ["# GeoPT for Robotics: H1 正确风向风场比较", "", "## 汇总", "",
             f"| 任务 | 初始化 | {seed_count} 个 seed 相对 L2（均值 ± 标准差） | 单风况推理时间（秒） |",
             "|---|---|---:|---:|"]
    aggregate = []
    for task in ("volume", "surface"):
        for initialization in ("pretrained", "scratch"):
            selected = [row for row in rows if row["task"] == task and row["initialization"] == initialization]
            if not selected:
                continue
            errors = np.asarray([row["relative_l2"] for row in selected])
            elapsed = np.asarray([row["inference_seconds"] for row in selected])
            lines.append(f"| {task} | {initialization} | {errors.mean():.6f} ± {errors.std():.6f} | {elapsed.mean():.3f} |")
            aggregate.append({"task": task, "initialization": initialization,
                              "relative_l2_mean": float(errors.mean()), "relative_l2_std": float(errors.std()),
                              "inference_seconds_mean": float(elapsed.mean())})
    run_root = Path(config["run_root"])
    convergence = []
    for path in sorted((run_root / "cases").glob("*/convergence.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("accepted"):
            convergence.append((path.parent.name, payload.get("latest_time")))
    train_summary_path = run_root / "models/volume/pretrained/seed_17/train_summary.json"
    history_path = run_root / "models/volume/pretrained/seed_17/history.json"
    checkpoint_path = run_root / "models/volume/pretrained/seed_17/best.pt"
    train_summary = json.loads(train_summary_path.read_text(encoding="utf-8")) if train_summary_path.exists() else {}
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    best_epoch = min(history, key=lambda row: row["validation_relative_l2"])["epoch"] if history else "未知"

    lines.extend(["", "## 计算与训练状态", "",
                  f"- 正确迎风方向：`(-U cos(yaw), -U sin(yaw), 0)`；H1 身体前向为 `+X`。",
                  f"- OpenFOAM：{len(convergence)}/16 个工况通过联合收敛判据。",
                  f"- GeoPT：最多 {config['model']['epochs']} epochs，实际完成 {train_summary.get('epochs_completed', '未知')} epochs，早停耐心 {config['model']['patience']}。",
                  f"- 最优 checkpoint：第 {best_epoch} epoch，`{checkpoint_path}`。",
                  f"- 最佳验证相对 L2：{train_summary.get('best_validation_relative_l2', float('nan')):.6f}。",
                  "", "## 测试风况", "",
                  "| 工况 | 速度相对 L2 | 速度模长 MAE (m/s) | 压力 RMSE (Pa) | 推理 (s) | 加速比 |",
                  "|---|---:|---:|---:|---:|---:|"])
    volume_metrics = next((json.loads(path.read_text(encoding="utf-8"))
                           for path in sorted(metrics_root.glob("volume/pretrained/seed_*.json"))), None)
    if volume_metrics:
        for case in volume_metrics["cases"]:
            lines.append(
                f"| {case['case_id']} | {case['velocity_relative_l2']:.6f} | "
                f"{case['speed_mae_m_s']:.6f} | {case['pressure_rmse_pa']:.6f} | "
                f"{case['inference_seconds']:.3f} | {case['inference_speedup']:.0f}x |"
            )
    figure_dir = run_root / "figures/volume/pretrained/seed_17"
    lines.extend(["", "## 图表", "",
                  f"二维误差图、三维误差图及 OpenFOAM/GeoPT 对比图位于 `{figure_dir}`。",
                  "每个测试风况包含速度、压力、二维误差和三维误差四张图。",
                  "", "## 解释", "",
                  "该实验验证固定 H1 几何上对未见风速和偏航角的泛化，不代表对新姿态或新机器人几何的泛化。",
                  "GeoPT 权重是预训练骨干；四维流场输出头由机器人 CFD 数据重新训练。", ""])
    output = Path(config["run_root"]) / "REPORT_ZH.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    (Path(config["run_root"]) / "metrics/summary.json").write_text(
        json.dumps({"runs": rows, "aggregate": aggregate}, indent=2), encoding="utf-8")
    visualize_all(config)
    return output
