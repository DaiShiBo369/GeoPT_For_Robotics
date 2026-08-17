"""Create a concise report once all four fixed-budget runs have completed."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


MODELS = ("dynamic_geopt", "dynamic_scratch", "mgn_knn", "sdf_gns")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def last_validation(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    values = [row for row in rows if row["validation_checked"] == "True"]
    return values[-1]


def main() -> None:
    args = parse_args()
    rows = []
    for name in MODELS:
        summary_path = args.run_root / name / "summary.json"
        history_path = args.run_root / name / "epoch_history.csv"
        if not summary_path.is_file() or not history_path.is_file():
            raise RuntimeError(f"missing completed run for {name}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        validation = last_validation(history_path)
        rows.append({
            "model": name,
            "epochs": summary["epochs_completed"],
            "best_epoch": summary["best_epoch"],
            "best_validation": summary["best_validation_rollout_relative_l2"],
            "last_validation": validation["validation_rollout_relative_l2"],
            "test_one_step": summary["test_one_step"]["loss"],
            "test_rollout": summary["test_full_cycle_rollout"]["relative_l2_mean"],
            "test_final": summary["test_full_cycle_rollout"]["relative_l2_final_mean"],
            "persistence": summary["persistence_full_cycle_rollout"]["relative_l2_mean"],
        })
    lines = [
        "# H1 5 风况短预算四模型比较（最多 500 Epoch）",
        "",
        "该报告使用 3/1/1 trajectory 临时划分、70k 固定点缓存和 seed 17。",
        "它采用 250 epoch 最小训练期和保守早停，不替代正在运行的 3000 epoch 严格轨道或未来 16 风况结果。",
        "",
        "| 模型 | epochs | 最佳验证 rollout L2 | 测试单步 MSE | 测试 199 步 rollout L2 | 最终步 L2 | persistence L2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['epochs']} | {row['best_validation']:.6f} | "
            f"{row['test_one_step']:.6f} | {row['test_rollout']:.6f} | "
            f"{row['test_final']:.6f} | {row['persistence']:.6f} |"
        )
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.run_root / "short200_metrics.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
