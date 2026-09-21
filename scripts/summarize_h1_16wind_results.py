#!/usr/bin/env python3
"""Summarize the H1 16-wind full-point training matrices."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path("/essfs10/daishibo")
WORKSPACE = ROOT / "workspaces/geopt-dynamic-cfd-16wind-production"
RUN_ROOT = ROOT / "data/geopt_dynamic_cfd_runs"
OUT_DIR = WORKSPACE / "docs" / "h1_16wind_results_20260816"
FIG_DIR = WORKSPACE / "docs" / "figures" / "h1_16wind_results_20260816"
REPORT_PATH = WORKSPACE / "docs" / "H1_16WIND_RESULTS_REVIEW_20260816_ZH.md"

BUDGETS = [
    ("1500-update", RUN_ROOT / "h1_16wind_fullpoint_1500update_full_v1", 1500),
    ("500-update", RUN_ROOT / "h1_16wind_fullpoint_500update_full_v1", 500),
]

MODEL_ORDER = ["dynamic_geopt", "dynamic_scratch", "mgn_knn", "sdf_gns"]
MODEL_LABELS = {
    "dynamic_geopt": "DynTransolver+GeoPT",
    "dynamic_scratch": "DynTransolver Scratch",
    "mgn_knn": "MGN-kNN",
    "sdf_gns": "SDF-GNS",
}
MODEL_SHORT = {
    "dynamic_geopt": "GeoPT",
    "dynamic_scratch": "Scratch",
    "mgn_knn": "MGN",
    "sdf_gns": "SDF",
}
COLORS = {
    "dynamic_geopt": "#00897B",
    "dynamic_scratch": "#455A64",
    "mgn_knn": "#D81B60",
    "sdf_gns": "#F9A825",
}


@dataclass(frozen=True)
class RunRow:
    budget: str
    model: str
    seed: int
    epochs_completed: int
    best_epoch: int
    best_validation_rollout_l2: float
    status: str
    run_dir: Path
    final_evaluation_present: bool


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_runs() -> list[RunRow]:
    rows: list[RunRow] = []
    for budget, root, _updates in BUDGETS:
        for model in MODEL_ORDER:
            for summary_path in sorted((root / "runs" / model).glob("seed_*/summary.json")):
                seed = int(summary_path.parent.name.split("_", 1)[1])
                summary = read_json(summary_path)
                rows.append(
                    RunRow(
                        budget=budget,
                        model=model,
                        seed=seed,
                        epochs_completed=int(summary.get("epochs_completed", 0)),
                        best_epoch=int(summary.get("best_epoch", 0)),
                        best_validation_rollout_l2=float(
                            summary.get("best_validation_rollout_relative_l2", math.nan)
                        ),
                        status=str(summary.get("status", "")),
                        run_dir=summary_path.parent,
                        final_evaluation_present=(summary_path.parent / "final_evaluation.json").exists(),
                    )
                )
    return sorted(rows, key=lambda r: (r.budget, MODEL_ORDER.index(r.model), r.seed))


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else math.nan


def sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate_runs(rows: list[RunRow]) -> list[dict]:
    grouped: dict[tuple[str, str], list[RunRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.budget, row.model)].append(row)

    out: list[dict] = []
    for budget, _root, updates in BUDGETS:
        for model in MODEL_ORDER:
            group = grouped[(budget, model)]
            vals = [r.best_validation_rollout_l2 for r in group]
            epochs = [r.best_epoch for r in group]
            out.append(
                {
                    "budget": budget,
                    "updates": updates,
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "n": len(group),
                    "mean_best_validation_rollout_l2": mean(vals),
                    "std_best_validation_rollout_l2": sample_std(vals),
                    "min_best_validation_rollout_l2": min(vals) if vals else math.nan,
                    "max_best_validation_rollout_l2": max(vals) if vals else math.nan,
                    "mean_best_epoch": mean(epochs),
                    "std_best_epoch": sample_std(epochs),
                    "final_evaluations": sum(r.final_evaluation_present for r in group),
                }
            )
    return out


def write_csv(rows: list[RunRow], aggregates: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_seed_path = OUT_DIR / "h1_16wind_per_seed_validation_metrics.csv"
    with per_seed_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "budget",
                "model",
                "seed",
                "epochs_completed",
                "best_epoch",
                "best_validation_rollout_relative_l2",
                "status",
                "final_evaluation_present",
                "run_dir",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.budget,
                    row.model,
                    row.seed,
                    row.epochs_completed,
                    row.best_epoch,
                    f"{row.best_validation_rollout_l2:.12g}",
                    row.status,
                    int(row.final_evaluation_present),
                    str(row.run_dir),
                ]
            )

    aggregate_path = OUT_DIR / "h1_16wind_aggregate_validation_metrics.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "budget",
            "updates",
            "model",
            "model_label",
            "n",
            "mean_best_validation_rollout_l2",
            "std_best_validation_rollout_l2",
            "min_best_validation_rollout_l2",
            "max_best_validation_rollout_l2",
            "mean_best_epoch",
            "std_best_epoch",
            "final_evaluations",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in aggregates:
            writer.writerow(row)


def read_curve(run_dir: Path) -> list[tuple[int, float]]:
    path = run_dir / "epoch_history.csv"
    if not path.exists():
        return []
    curve: list[tuple[int, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for item in csv.DictReader(f):
            if item.get("validation_checked") != "True":
                continue
            value = item.get("validation_rollout_relative_l2_smoothed") or ""
            if not value:
                continue
            curve.append((int(item["epoch"]), float(value)))
    return curve


def plot_aggregate(aggregates: list[dict]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    budgets = [b[0] for b in BUDGETS]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = list(range(len(MODEL_ORDER)))
    width = 0.34
    offsets = [-width / 2, width / 2]
    for idx, budget in enumerate(budgets):
        vals = [
            next(
                a["mean_best_validation_rollout_l2"]
                for a in aggregates
                if a["budget"] == budget and a["model"] == model
            )
            for model in MODEL_ORDER
        ]
        errs = [
            next(
                a["std_best_validation_rollout_l2"]
                for a in aggregates
                if a["budget"] == budget and a["model"] == model
            )
            for model in MODEL_ORDER
        ]
        ax.bar(
            [v + offsets[idx] for v in x],
            vals,
            width=width,
            yerr=errs,
            capsize=4,
            label=budget,
            color=["#009688", "#607D8B"][idx],
            edgecolor="#222222",
            linewidth=0.7,
        )
    ax.set_title("H1 16-wind validation rollout L2")
    ax.set_ylabel("Best validation 25-step relative L2 (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
    ax.grid(axis="y", alpha=0.28)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "aggregate_validation_rollout_l2.png", dpi=180)
    plt.close(fig)


def plot_per_seed(rows: list[RunRow]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax, (budget, _root, _updates) in zip(axes, BUDGETS):
        for i, model in enumerate(MODEL_ORDER):
            vals = [r for r in rows if r.budget == budget and r.model == model]
            for row in vals:
                ax.scatter(
                    i + (row.seed - 29) * 0.012,
                    row.best_validation_rollout_l2,
                    s=50,
                    color=COLORS[model],
                    edgecolor="#222222",
                    linewidth=0.5,
                    zorder=3,
                )
                ax.text(
                    i + 0.045,
                    row.best_validation_rollout_l2,
                    str(row.seed),
                    fontsize=8,
                    va="center",
                    color="#333333",
                )
        ax.set_title(budget)
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
        ax.grid(axis="y", alpha=0.28)
    axes[0].set_ylabel("Best validation 25-step relative L2")
    fig.suptitle("Per-seed validation result")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "per_seed_validation_rollout_l2.png", dpi=180)
    plt.close(fig)


def plot_curves(rows: list[RunRow]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for budget, _root, _updates in BUDGETS:
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        for model in MODEL_ORDER:
            curves = [read_curve(r.run_dir) for r in rows if r.budget == budget and r.model == model]
            by_epoch: dict[int, list[float]] = defaultdict(list)
            for curve in curves:
                for epoch, value in curve:
                    by_epoch[epoch].append(value)
            epochs = sorted(by_epoch)
            if not epochs:
                continue
            means = [mean(by_epoch[e]) for e in epochs]
            stds = [sample_std(by_epoch[e]) for e in epochs]
            ax.plot(epochs, means, label=MODEL_SHORT[model], color=COLORS[model], linewidth=2.2)
            lower = [m - s for m, s in zip(means, stds)]
            upper = [m + s for m, s in zip(means, stds)]
            ax.fill_between(epochs, lower, upper, color=COLORS[model], alpha=0.14, linewidth=0)
        ax.set_title(f"{budget}: validation rollout curve")
        ax.set_xlabel("Training update")
        ax.set_ylabel("Smoothed validation 25-step relative L2")
        ax.grid(alpha=0.28)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        safe_budget = budget.replace("-", "_")
        fig.savefig(FIG_DIR / f"{safe_budget}_validation_curve.png", dpi=180)
        plt.close(fig)


def plot_best_epoch(rows: list[RunRow]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax, (budget, _root, updates) in zip(axes, BUDGETS):
        for i, model in enumerate(MODEL_ORDER):
            vals = [r for r in rows if r.budget == budget and r.model == model]
            for row in vals:
                ax.scatter(
                    i + (row.seed - 29) * 0.012,
                    row.best_epoch,
                    s=50,
                    color=COLORS[model],
                    edgecolor="#222222",
                    linewidth=0.5,
                )
        ax.axhline(updates, color="#444444", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.set_title(budget)
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER])
        ax.set_ylim(0, max(1600, updates * 1.05))
        ax.grid(axis="y", alpha=0.28)
    axes[0].set_ylabel("Best checkpoint update")
    fig.suptitle("Best checkpoint selected by validation rollout")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "best_epoch_by_seed.png", dpi=180)
    plt.close(fig)


def fmt_float(value: float, digits: int = 4) -> str:
    if math.isnan(value):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_pm(mean_value: float, std_value: float, digits: int = 4) -> str:
    return f"{fmt_float(mean_value, digits)} ± {fmt_float(std_value, digits)}"


def status_marker(path: Path) -> str:
    if not path.exists():
        return "missing"
    markers = [
        "INVALID_DATA_DO_NOT_USE.md",
        "RUN_SUPERSEDED.md",
        "RESTARTED_BEFORE_EPOCH_1.md",
        "ALL_WORKERS_FINISHED",
        "COMPLETE",
        "PIPELINE_COMPLETE",
        "MONITOR_COMPLETE",
        "SMOKE_PASSED",
        "RELEASE_GPU_FOR_1500",
    ]
    present = [m for m in markers if (path / m).exists()]
    return ", ".join(present) if present else "artifacts_only"


def experiment_inventory() -> list[tuple[str, str, str]]:
    items = [
        ("h1_16wind_fullpoint_1500update_full_v1", "正式 16 风况、250k 点、1500 updates、四模型三 seed；训练完成，最终 test 待补跑。", "formal-training"),
        ("h1_16wind_fullpoint_500update_full_v1", "正式 16 风况、250k 点、500 updates、四模型三 seed；训练完成，最终 test 待补跑。", "formal-training"),
        ("h1_16wind_fullpoint_200update_underfit_v2", "200-update 欠拟合支线；为释放 GPU 给 1500 主实验而中止/降级，不能作完整矩阵结论。", "partial"),
        ("h1_16wind_fullpoint_200update_underfit_v1", "200-update 初始尝试，epoch 1 前重启；不使用。", "superseded"),
        ("h1_16wind_fullpoint_epoch_budget_v1", "全点数数据准入、clean manifest、normalizer 和早期预算矩阵；训练协议已被 1500/500 矩阵替代。", "audit"),
        ("h1_16wind_restart_v1", "16 风况 transition 质量复审和污染排除审计；不是训练结果。", "audit"),
        ("h1_16wind_partial_5traj_v1", "早期 5 风况实验，被污染审计标记为无效；不进入结论。", "invalid"),
        ("h1_frame_scaling_30k_200e_delivery_20260814", "30k 点、200 epoch、训练帧数消融交付包；有 test 指标，但属于旧诊断口径，不是 16 风况正式实验。", "diagnostic-complete"),
        ("h1_fair_comparison_30k_delayed_es_v1", "30k 点公平对比，延迟早停；有报告，但不是 16 风况全点数正式矩阵。", "diagnostic-complete"),
        ("h1_cellcenter_30k_1000e_v1", "30k cell-center、1000 epoch 诊断实验；用于早期动态代理验证。", "diagnostic-complete"),
        ("h1_autotune_8192_v1", "8192 点自动调参；支撑配置选择，不是最终 16 风况结论。", "diagnostic-complete"),
        ("h1_graph_mgn_4096_20e_v1 / h1_graph_sdf_4096_20e_v1", "4096 点图模型 smoke/pilot；只证明图基线可运行。", "pilot"),
        ("h1_legacy_200frame_overfit_v1 / h1_legacy_overfit_v0", "旧 H1 200 帧 overfit 诊断；不代表跨风况泛化。", "diagnostic"),
        ("eagle_step_pretrain_v1", "RealPDE/Eagle 预训练 smoke；非 H1 机器人风况实验。", "external-smoke"),
    ]
    out = []
    for name, note, kind in items:
        if " / " in name:
            status = "see individual dirs"
        else:
            status = status_marker(RUN_ROOT / name)
        out.append((name, kind, status, note))
    return out


def write_report(rows: list[RunRow], aggregates: list[dict]) -> None:
    by_budget_model = {(a["budget"], a["model"]): a for a in aggregates}
    agg_1500_geopt = by_budget_model[("1500-update", "dynamic_geopt")]
    agg_1500_scratch = by_budget_model[("1500-update", "dynamic_scratch")]
    agg_500_geopt = by_budget_model[("500-update", "dynamic_geopt")]
    agg_500_scratch = by_budget_model[("500-update", "dynamic_scratch")]
    lines: list[str] = []
    lines.append("# H1 16 风况 GeoPT 动态 CFD 结果整理")
    lines.append("")
    lines.append("> 生成日期：2026-08-16。该报告只整理已落盘结果；没有把未运行的最终 test rollout 写成结论。")
    lines.append("")
    lines.append("## 结论先行")
    lines.append("")
    lines.append("- 当前可用的正式 16 风况结果是两个全点数训练矩阵：`1500-update` 和 `500-update`，每个矩阵为四模型 × 三 seeds，共 12 个训练 run。")
    lines.append("- 两个矩阵都已生成 best checkpoint 和训练期 validation 指标；所有 `summary.json` 当前状态均为 `training_completed_pending_final_evaluation`。")
    lines.append("- 因训练脚本显式使用 `--skip-final-evaluation`，四条隔离 test 风况的完整 199-step rollout 尚未落盘；因此下面的主指标是 validation split 的 25-step rollout relative L2。")
    lines.append(
        "- 在 1500-update 验证指标上，DynamicTransolver+GeoPT 最好："
        f"`{fmt_pm(agg_1500_geopt['mean_best_validation_rollout_l2'], agg_1500_geopt['std_best_validation_rollout_l2'])}`；"
        f"同架构 scratch 为 `{fmt_pm(agg_1500_scratch['mean_best_validation_rollout_l2'], agg_1500_scratch['std_best_validation_rollout_l2'])}`。"
    )
    lines.append(
        "- 在 500-update 验证指标上，DynamicTransolver+GeoPT 为 "
        f"`{fmt_pm(agg_500_geopt['mean_best_validation_rollout_l2'], agg_500_geopt['std_best_validation_rollout_l2'])}`，"
        f"scratch 为 `{fmt_pm(agg_500_scratch['mean_best_validation_rollout_l2'], agg_500_scratch['std_best_validation_rollout_l2'])}`；"
        "差距小于 1500-update。"
    )
    lines.append("- MGN-kNN 与 SDF-GNS 在本次 250k 全点数验证指标上均落后于两个 DynamicTransolver。")
    lines.append("")
    lines.append("## 实验口径")
    lines.append("")
    lines.append("| 项 | 口径 |")
    lines.append("|---|---|")
    lines.append("| 数据 | H1 16 条风况轨迹，每条 200 帧，固定 250,000 个 Eulerian 点 |")
    lines.append("| 划分 | 10 train / 2 validation / 4 test，trajectory-level 隔离 |")
    lines.append("| 训练单位 | 1 epoch = 1 optimizer update = 1 个随机 transition 的完整 250k 点输入 |")
    lines.append("| 验证 | 训练中按固定 validation transitions 计算 one-step MSE，并执行 25-step validation rollout |")
    lines.append("| checkpoint | 以 smoothed validation rollout relative L2 选择 best checkpoint |")
    lines.append("| 当前缺口 | 4 条 test 风况的最终 199-step rollout 尚未执行或尚未落盘 |")
    lines.append("")
    lines.append("## 聚合结果")
    lines.append("")
    lines.append("| Budget | 模型 | n | best validation rollout L2 | best epoch | final eval |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for budget, _root, _updates in BUDGETS:
        for model in MODEL_ORDER:
            agg = by_budget_model[(budget, model)]
            lines.append(
                "| "
                + " | ".join(
                    [
                        budget,
                        MODEL_LABELS[model],
                        str(agg["n"]),
                        fmt_pm(agg["mean_best_validation_rollout_l2"], agg["std_best_validation_rollout_l2"]),
                        fmt_pm(agg["mean_best_epoch"], agg["std_best_epoch"], digits=1),
                        f'{agg["final_evaluations"]}/{agg["n"]}',
                    ]
                )
                + " |"
            )
    lines.append("")
    for budget, _root, _updates in BUDGETS:
        geopt = by_budget_model[(budget, "dynamic_geopt")]["mean_best_validation_rollout_l2"]
        scratch = by_budget_model[(budget, "dynamic_scratch")]["mean_best_validation_rollout_l2"]
        improvement = (scratch - geopt) / scratch * 100.0
        lines.append(f"- `{budget}`：GeoPT 相对 scratch 的 validation rollout L2 低 `{improvement:.2f}%`。")
    lines.append("")
    lines.append("## 三随机种子结果")
    lines.append("")
    lines.append("| Budget | 模型 | seed | epochs | best epoch | best validation rollout L2 | status |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for budget, _root, _updates in BUDGETS:
        for model in MODEL_ORDER:
            for row in [r for r in rows if r.budget == budget and r.model == model]:
                lines.append(
                    f"| {budget} | {MODEL_LABELS[model]} | {row.seed} | {row.epochs_completed} | "
                    f"{row.best_epoch} | {row.best_validation_rollout_l2:.6f} | {row.status} |"
                )
    lines.append("")
    lines.append("## 图表")
    lines.append("")
    rel_fig = "figures/h1_16wind_results_20260816"
    lines.append(f"![Aggregate validation rollout L2]({rel_fig}/aggregate_validation_rollout_l2.png)")
    lines.append("")
    lines.append(f"![Per-seed validation rollout L2]({rel_fig}/per_seed_validation_rollout_l2.png)")
    lines.append("")
    lines.append(f"![1500 validation curve]({rel_fig}/1500_update_validation_curve.png)")
    lines.append("")
    lines.append(f"![500 validation curve]({rel_fig}/500_update_validation_curve.png)")
    lines.append("")
    lines.append(f"![Best epoch by seed]({rel_fig}/best_epoch_by_seed.png)")
    lines.append("")
    lines.append("## 其它实验盘点")
    lines.append("")
    lines.append("有其它实验，但它们和当前正式 16 风况全点数矩阵不是同一结论口径。下面按可用性列出：")
    lines.append("")
    lines.append("| 实验目录 | 类型 | 状态标记 | 可否进入正式 16 风况结论 | 说明 |")
    lines.append("|---|---|---|---|---|")
    for name, kind, status, note in experiment_inventory():
        usable = "是" if name in {
            "h1_16wind_fullpoint_1500update_full_v1",
            "h1_16wind_fullpoint_500update_full_v1",
        } else "否"
        lines.append(f"| `{name}` | {kind} | `{status}` | {usable} | {note} |")
    lines.append("")
    lines.append("另有静态/稳态机器人风况实验位于 `data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2`。它是 H1 固定几何 OpenFOAM/GeoPT 对比管线，有独立 `REPORT_ZH.md` 和 `metrics/summary.json`，但不是本报告的动态 16-wind autoregressive CFD 矩阵。")
    lines.append("")
    lines.append("## 下一步")
    lines.append("")
    lines.append("1. 对 1500-update 和 500-update 的 best checkpoint 运行受控并发最终评估，生成每个 run 的 `final_evaluation.json`。")
    lines.append("2. 最终评估应使用四条隔离 test 风况的完整 199-step rollout，并同时记录 persistence baseline。")
    lines.append("3. 补齐后再更新本报告，把当前 validation proxy 结论升级为正式 test 泛化结论。")
    lines.append("")
    lines.append("## 机器可读产物")
    lines.append("")
    lines.append("- `docs/h1_16wind_results_20260816/h1_16wind_per_seed_validation_metrics.csv`")
    lines.append("- `docs/h1_16wind_results_20260816/h1_16wind_aggregate_validation_metrics.csv`")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = collect_runs()
    aggregates = aggregate_runs(rows)
    write_csv(rows, aggregates)
    plot_aggregate(aggregates)
    plot_per_seed(rows)
    plot_curves(rows)
    plot_best_epoch(rows)
    write_report(rows, aggregates)
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote figures under {FIG_DIR}")
    print(f"Wrote CSVs under {OUT_DIR}")


if __name__ == "__main__":
    main()
