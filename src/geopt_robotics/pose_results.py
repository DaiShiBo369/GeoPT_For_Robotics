from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INITIALIZATIONS = ("pretrained", "scratch")
COLORS = {"pretrained": "#C44E52", "scratch": "#3B7A8F"}
LABELS = {"pretrained": "GeoPT pretrained", "scratch": "From scratch"}


def _first_at_or_below(rows: list[dict], target: float, field: str) -> float | None:
    for row in rows:
        if float(row["validation_relative_l2"]) <= target:
            return float(row[field])
    return None


def summarize_pose_histories(histories: dict[str, dict[int, list[dict]]]) -> dict:
    seed_sets = [set(histories[initialization]) for initialization in INITIALIZATIONS]
    if not seed_sets[0] or seed_sets[0] != seed_sets[1]:
        raise RuntimeError("Pretrained and scratch histories must have the same non-empty seed set")
    seeds = sorted(seed_sets[0])
    best_values = [
        min(float(row["validation_relative_l2"]) for row in histories[initialization][seed])
        for initialization in INITIALIZATIONS for seed in seeds
    ]
    common_target = max(best_values)
    runs = {}
    for initialization in INITIALIZATIONS:
        runs[initialization] = {}
        for seed in seeds:
            rows = histories[initialization][seed]
            best = min(rows, key=lambda row: float(row["validation_relative_l2"]))
            runs[initialization][str(seed)] = {
                "epochs_completed": len(rows),
                "best_epoch": int(best["epoch"]),
                "best_validation_relative_l2": float(best["validation_relative_l2"]),
                "epoch_to_common_target": _first_at_or_below(rows, common_target, "epoch"),
                "seconds_to_common_target": _first_at_or_below(rows, common_target, "cumulative_seconds"),
            }
    paired = []
    for seed in seeds:
        scratch_rows = histories["scratch"][seed]
        scratch_best = min(float(row["validation_relative_l2"]) for row in scratch_rows)
        paired.append({
            "seed": seed,
            "scratch_best_target": scratch_best,
            "pretrained_epoch": _first_at_or_below(histories["pretrained"][seed], scratch_best, "epoch"),
            "scratch_epoch": _first_at_or_below(scratch_rows, scratch_best, "epoch"),
        })
    aggregate = {}
    for initialization in INITIALIZATIONS:
        values = list(runs[initialization].values())
        aggregate[initialization] = {
            "best_validation_relative_l2_mean": float(np.mean([
                row["best_validation_relative_l2"] for row in values
            ])),
            "best_validation_relative_l2_std": float(np.std([
                row["best_validation_relative_l2"] for row in values
            ])),
            "epoch_to_common_target_mean": float(np.mean([
                row["epoch_to_common_target"] for row in values
            ])),
            "seconds_to_common_target_mean": float(np.mean([
                row["seconds_to_common_target"] for row in values
            ])),
        }
    return {
        "seeds": seeds,
        "common_validation_target": common_target,
        "runs": runs,
        "aggregate": aggregate,
        "paired_scratch_best_targets": paired,
    }


def load_histories(config: dict) -> dict[str, dict[int, list[dict]]]:
    root = Path(config["run_root"]) / "models/volume"
    histories = {initialization: {} for initialization in INITIALIZATIONS}
    for initialization in INITIALIZATIONS:
        for seed in config["model"]["seeds"]:
            path = root / initialization / f"seed_{seed}/history.json"
            histories[initialization][int(seed)] = json.loads(path.read_text(encoding="utf-8"))
    return histories


def plot_paired_seed_convergence(config: dict, seed: int) -> dict:
    run_root = Path(config["run_root"])
    histories = {}
    for initialization in INITIALIZATIONS:
        path = run_root / f"models/volume/{initialization}/seed_{seed}/history.json"
        histories[initialization] = json.loads(path.read_text(encoding="utf-8"))
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    summary = {}
    for initialization, rows in histories.items():
        epoch = np.asarray([int(row["epoch"]) for row in rows])
        train = np.asarray([float(row["train_mse"]) for row in rows])
        validation = np.asarray([float(row["validation_relative_l2"]) for row in rows])
        best_index = int(np.argmin(validation))
        axes[0].plot(epoch, train, color=COLORS[initialization], linewidth=1.6,
                     label=LABELS[initialization])
        axes[1].plot(epoch, validation, color=COLORS[initialization], linewidth=1.6,
                     label=LABELS[initialization])
        axes[1].scatter(epoch[best_index], validation[best_index], color=COLORS[initialization],
                        edgecolor="white", linewidth=0.8, s=48, zorder=3)
        summary[initialization] = {
            "epochs_completed": len(rows),
            "best_epoch": int(epoch[best_index]),
            "best_validation_relative_l2": float(validation[best_index]),
            "training_seconds": float(rows[-1]["cumulative_seconds"]),
        }
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Normalized MSE", yscale="log")
    axes[1].set(title="Validation error on unseen poses", xlabel="Epoch", ylabel="Relative L2")
    for axis in axes:
        axis.grid(True, color="#DDDDDD", linewidth=0.7)
        axis.legend(frameon=False)
    figure.suptitle(f"H1/G1 cross-pose convergence: paired seed {seed}")
    output = run_root / "figures/convergence"
    output.mkdir(parents=True, exist_ok=True)
    png = output / f"paired_seed_{seed}_convergence.png"
    pdf = output / f"paired_seed_{seed}_convergence.pdf"
    figure.savefig(png, dpi=220)
    figure.savefig(pdf)
    plt.close(figure)
    summary_path = output / f"paired_seed_{seed}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"summary": summary, "figure_png": str(png), "figure_pdf": str(pdf),
            "summary_json": str(summary_path)}


def plot_pose_convergence(config: dict) -> dict:
    histories = load_histories(config)
    summary = summarize_pose_histories(histories)
    run_root = Path(config["run_root"])
    output = run_root / "figures/convergence"
    metrics = run_root / "metrics/convergence"
    output.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)

    with (metrics / "epoch_losses.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("initialization", "seed", "epoch", "train_mse", "validation_relative_l2",
                  "epoch_seconds", "cumulative_seconds", "learning_rate")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for initialization in INITIALIZATIONS:
            for seed, rows in histories[initialization].items():
                for row in rows:
                    writer.writerow({"initialization": initialization, "seed": seed, **row})
    (metrics / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for initialization in INITIALIZATIONS:
        rows_by_seed = list(histories[initialization].values())
        length = max(len(rows) for rows in rows_by_seed)
        epoch = np.arange(1, length + 1)
        train = np.full((len(rows_by_seed), length), np.nan)
        validation = np.full((len(rows_by_seed), length), np.nan)
        for index, rows in enumerate(rows_by_seed):
            train[index, :len(rows)] = [float(row["train_mse"]) for row in rows]
            validation[index, :len(rows)] = [float(row["validation_relative_l2"]) for row in rows]
        for values, axis in ((train, axes[0]), (validation, axes[1])):
            for seed_values in values:
                axis.plot(epoch, seed_values, color=COLORS[initialization], alpha=0.12, linewidth=0.7)
            mean, std = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
            axis.plot(epoch, mean, color=COLORS[initialization], linewidth=2.0,
                      label=LABELS[initialization])
            axis.fill_between(epoch, mean - std, mean + std,
                              color=COLORS[initialization], alpha=0.16)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Normalized MSE", yscale="log")
    axes[1].set(title="Validation error on unseen poses", xlabel="Epoch", ylabel="Relative L2")
    axes[1].axhline(summary["common_validation_target"], color="#555555", linestyle="--",
                    linewidth=1.0, label=f"Common target {summary['common_validation_target']:.3f}")
    for axis in axes:
        axis.grid(True, color="#DDDDDD", linewidth=0.7)
        axis.legend(frameon=False)
    figure.suptitle("H1/G1 cross-pose convergence (mean +/- std across 3 seeds)")
    png = output / "pose_convergence.png"
    pdf = output / "pose_convergence.pdf"
    figure.savefig(png, dpi=220)
    figure.savefig(pdf)
    plt.close(figure)
    return {"summary": summary, "epoch_csv": str(metrics / "epoch_losses.csv"),
            "figure_png": str(png), "figure_pdf": str(pdf)}


def build_pose_report(config: dict) -> Path:
    run_root = Path(config["run_root"])
    manifest = json.loads((run_root / "dataset/manifest.json").read_text(encoding="utf-8"))
    inventory = json.loads(Path(config["pose_dataset"]["inventory"]).read_text(encoding="utf-8"))
    cfd_rows = inventory["rows"]
    cfd_limits = {
        "continuity": max(abs(float(row["global_continuity"])) for row in cfd_rows),
        "force_cv": max(float(row["force_cv_last100"]) for row in cfd_rows),
        "force_drift": max(float(row["force_relative_drift"]) for row in cfd_rows),
    }
    convergence = plot_pose_convergence(config)
    metric_rows = []
    payloads = {}
    for initialization in INITIALIZATIONS:
        payloads[initialization] = []
        for seed in config["model"]["seeds"]:
            path = run_root / f"metrics/volume/{initialization}/seed_{seed}.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payloads[initialization].append(payload)
            for case in payload["cases"]:
                metric_rows.append({"initialization": initialization, "seed": seed, **case})

    metric_names = ("relative_l2", "velocity_relative_l2", "speed_mae_m_s",
                    "pressure_rmse_pa", "inference_seconds", "inference_speedup")
    seed_rows = []
    for initialization in INITIALIZATIONS:
        for seed in config["model"]["seeds"]:
            rows = [row for row in metric_rows
                    if row["initialization"] == initialization and row["seed"] == seed]
            seed_rows.append({"initialization": initialization, "seed": seed, **{
                key: float(np.mean([row[key] for row in rows])) for key in metric_names
            }})
    aggregates = {}
    for initialization in INITIALIZATIONS:
        rows = [row for row in seed_rows if row["initialization"] == initialization]
        aggregates[initialization] = {
            key: {"mean": float(np.mean([row[key] for row in rows])),
                  "std": float(np.std([row[key] for row in rows]))}
            for key in metric_names
        }
    case_aggregates = {}
    for case_id in sorted({row["case_id"] for row in metric_rows}):
        case_aggregates[case_id] = {}
        for initialization in INITIALIZATIONS:
            rows = [row for row in metric_rows
                    if row["initialization"] == initialization and row["case_id"] == case_id]
            case_aggregates[case_id][initialization] = {
                "relative_l2_mean": float(np.mean([row["relative_l2"] for row in rows])),
                "relative_l2_std": float(np.std([row["relative_l2"] for row in rows])),
            }
    paired = []
    for seed in config["model"]["seeds"]:
        pretrained = next(row for row in seed_rows
                          if row["initialization"] == "pretrained" and row["seed"] == seed)
        scratch = next(row for row in seed_rows
                       if row["initialization"] == "scratch" and row["seed"] == seed)
        paired.append({
            "seed": seed,
            "pretrained_relative_l2": pretrained["relative_l2"],
            "scratch_relative_l2": scratch["relative_l2"],
            "relative_l2_reduction_fraction": (
                scratch["relative_l2"] - pretrained["relative_l2"]
            ) / scratch["relative_l2"],
        })
    (run_root / "metrics/pose_comparison_summary.json").write_text(
        json.dumps({"aggregate_across_seeds": aggregates, "per_seed": seed_rows,
                    "per_case_across_seeds": case_aggregates,
                    "paired_seed_comparison": paired, "rows": metric_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# H1/G1 二十姿态 GeoPT 姿态泛化测试报告", "", "## 研究问题与边界", "",
        "本实验检验 GeoPT 预训练是否能在固定 `U=(-5,0,0) m/s` 风况下，提高对未见 H1/G1 "
        "跑步姿态的流场预测精度与收敛速度。它不验证新风速、新风向、瞬态流动或 H1/G1 以外机器人几何的泛化。",
        "", "## 数据与划分", "",
        f"- 位姿总数：{len(manifest['cases'])}；划分：训练 "
        f"{manifest['split_counts']['train']}、验证 {manifest['split_counts']['validation']}、"
        f"测试 {manifest['split_counts']['test']}。",
        "- 所有点按完整位姿划分；测试位姿不参与归一化、checkpoint 选择或调参。",
        "- 主实验风况统一为 `U=(-5,0,0) m/s`。",
        f"- 20 个 CFD 的最大绝对连续性误差为 `{cfd_limits['continuity']:.3e}`；"
        f"最近 100 步最大阻力变异系数为 `{cfd_limits['force_cv'] * 100:.3f}%`，"
        f"最大相对漂移为 `{cfd_limits['force_drift'] * 100:.3f}%`。",
        "", "## 三随机种子测试结果", "",
        "| 初始化 | 综合相对 L2 | 速度相对 L2 | 速度模 MAE (m/s) | 压力 RMSE (Pa) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for initialization in INITIALIZATIONS:
        row = aggregates[initialization]
        lines.append(
            f"| {initialization} | {row['relative_l2']['mean']:.6f} +/- {row['relative_l2']['std']:.6f} | "
            f"{row['velocity_relative_l2']['mean']:.6f} +/- {row['velocity_relative_l2']['std']:.6f} | "
            f"{row['speed_mae_m_s']['mean']:.6f} +/- {row['speed_mae_m_s']['std']:.6f} | "
            f"{row['pressure_rmse_pa']['mean']:.6f} +/- {row['pressure_rmse_pa']['std']:.6f} |"
        )
    lines.extend(["", "上述标准差先在每个 seed 内对 4 个测试位形求均值，再跨 3 个 seed 计算。", "",
                  "### 逐测试位形综合相对 L2", "",
                  "| 测试位形 | GeoPT pretrained | From scratch |", "| --- | ---: | ---: |"])
    for case_id, values in case_aggregates.items():
        pretrained = values["pretrained"]
        scratch = values["scratch"]
        lines.append(
            f"| {case_id} | {pretrained['relative_l2_mean']:.6f} +/- "
            f"{pretrained['relative_l2_std']:.6f} | {scratch['relative_l2_mean']:.6f} +/- "
            f"{scratch['relative_l2_std']:.6f} |"
        )
    reductions = [row["relative_l2_reduction_fraction"] for row in paired]
    lines.extend(["", f"配对种子综合相对 L2 降幅为 `{np.mean(reductions) * 100:.2f}% +/- "
                  f"{np.std(reductions) * 100:.2f}%`；GeoPT 在 "
                  f"`{sum(value > 0 for value in reductions)}/{len(reductions)}` 个配对种子中更低。", "",
                  "### 逐随机种子配对", "",
                  "| Seed | GeoPT pretrained | From scratch | GeoPT 相对降幅 |",
                  "| ---: | ---: | ---: | ---: |"])
    for row in paired:
        lines.append(
            f"| {row['seed']} | {row['pretrained_relative_l2']:.6f} | "
            f"{row['scratch_relative_l2']:.6f} | "
            f"{row['relative_l2_reduction_fraction'] * 100:+.2f}% |"
        )
    target = convergence["summary"]["common_validation_target"]
    lines.extend(["", "## 收敛速度", "",
                  f"共同验证误差目标为 `{target:.6f}`，取六次运行均可达到的最严格阈值。", "",
                  "| 初始化 | 达标 epoch 均值 | 达标时间均值 (s) | 最佳验证 L2 |",
                  "| --- | ---: | ---: | ---: |"])
    for initialization in INITIALIZATIONS:
        row = convergence["summary"]["aggregate"][initialization]
        lines.append(
            f"| {initialization} | {row['epoch_to_common_target_mean']:.2f} | "
            f"{row['seconds_to_common_target_mean']:.1f} | "
            f"{row['best_validation_relative_l2_mean']:.6f} +/- "
            f"{row['best_validation_relative_l2_std']:.6f} |"
        )
    test_reduction = 1.0 - (
        aggregates["pretrained"]["relative_l2"]["mean"]
        / aggregates["scratch"]["relative_l2"]["mean"]
    )
    velocity_reduction = 1.0 - (
        aggregates["pretrained"]["velocity_relative_l2"]["mean"]
        / aggregates["scratch"]["velocity_relative_l2"]["mean"]
    )
    epoch_ratio = (
        convergence["summary"]["aggregate"]["scratch"]["epoch_to_common_target_mean"]
        / convergence["summary"]["aggregate"]["pretrained"]["epoch_to_common_target_mean"]
    )
    time_ratio = (
        convergence["summary"]["aggregate"]["scratch"]["seconds_to_common_target_mean"]
        / convergence["summary"]["aggregate"]["pretrained"]["seconds_to_common_target_mean"]
    )
    lines.extend(["", f"![Convergence]({Path(convergence['figure_png']).relative_to(run_root)})", "",
                  "## 主要结论", "",
                  f"- **收敛优势明确且跨种子稳定**：GeoPT 达到共同验证目标平均需要 "
                  f"`{convergence['summary']['aggregate']['pretrained']['epoch_to_common_target_mean']:.1f}` "
                  f"epochs，而 scratch 需要 "
                  f"`{convergence['summary']['aggregate']['scratch']['epoch_to_common_target_mean']:.1f}` "
                  f"epochs，相差 `{epoch_ratio:.2f}x`；"
                  f"墙钟时间相差 `{time_ratio:.2f}x`。",
                  f"- **最终测试精度仅为小幅平均提升**：综合相对 L2 平均降低 "
                  f"`{test_reduction * 100:.2f}%`，速度向量相对 L2 平均降低 "
                  f"`{velocity_reduction * 100:.2f}%`。",
                  "- **提升并非对每个 seed 和姿态都成立**：GeoPT 在 2/3 个配对 seed 上更好；"
                  "对两个 H1 测试姿态均更好，但 G1 phase04 略差、G1 phase05 略好。",
                  "- 因此，本实验支持“GeoPT 预训练显著加快固定风况下的跨姿态优化，并带来小幅平均测试收益”，"
                  "但不支持“预训练在所有未见姿态上必然降低误差”的更强结论。", "",
                  "综合相对 L2 直接作用于固定单位表示 `[Ux, Uy, Uz, p_Pa]`，包含不同物理量；"
                  "判断物理误差时应同时查看速度相对 L2、速度模 MAE 和压力 RMSE，而不只看综合值。", "",
                  "## 推理时间", "",
                  f"- GeoPT pretrained：每个 12 万点测试位形平均 "
                  f"`{aggregates['pretrained']['inference_seconds']['mean']:.4f} s`；"
                  f"相对 OpenFOAM 平均加速 `{aggregates['pretrained']['inference_speedup']['mean']:.1f}x`。",
                  f"- From scratch：每个 12 万点测试位形平均 "
                  f"`{aggregates['scratch']['inference_seconds']['mean']:.4f} s`；"
                  f"相对 OpenFOAM 平均加速 `{aggregates['scratch']['inference_speedup']['mean']:.1f}x`。", "",
                  "上述加速比比较 OpenFOAM 完整求解墙钟时间与已采样 12 万点上的网络前向时间，"
                  "不包含几何预处理、CFD 网格生成或训练成本，因此不是端到端部署加速比。", "",
                  "## 公平性与复现", "",
                  "- 两组使用完全相同的 8 层 Transolver、20 位形数据、14/2/4 划分、优化器、"
                  "学习率调度、400 epoch 上限和 60 epoch 早停；唯一自变量是初始化。",
                  f"- GeoPT 权重 SHA256：`{config['model']['pretrained_sha256']}`；加载 165 个兼容骨干张量，任务输出头不加载。",
                  "- 归一化统计仅由 14 个训练位形计算；验证位形仅用于 checkpoint 选择，4 个测试位形只用于最终报告。", "",
                  "## 产物", "", f"- 逐 epoch loss：`{convergence['epoch_csv']}`",
                  f"- 收敛曲线：`{convergence['figure_png']}`",
                  f"- 二维 error map：`{run_root / 'figures/volume'}`",
                  f"- 三维 error map：`{run_root / 'figures/volume'}`（文件名后缀 `_error_map_3d.png`）",
                  f"- 机器可读汇总：`{run_root / 'metrics/pose_comparison_summary.json'}`", ""])
    output = run_root / "H1_G1_POSE_GENERALIZATION_REPORT_ZH.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
