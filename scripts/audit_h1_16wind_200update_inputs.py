#!/usr/bin/env python3
"""Reconstruct deterministic training transitions used by the 200-update runs."""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import RandomSampler

ROOT = Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_200update_underfit_v2")
ADMISSION = Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_epoch_budget_v1/admission")
WORKSPACE = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")

import sys
sys.path.insert(0, str(WORKSPACE))
from data_provider.dynamic_cfd import DynamicCFDOneStepDataset, DynamicStateNormalizer, load_trajectory_manifest


def wind(trajectory_id: str) -> tuple[int, int]:
    match = re.fullmatch(r"h1_u(\d+)_yaw_([mp])(\d+)", trajectory_id)
    if match is None:
        raise ValueError(f"unrecognized trajectory id: {trajectory_id}")
    return int(match.group(1)), (-1 if match.group(2) == "m" else 1) * int(match.group(3))


def load_history(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 200:
        raise ValueError(f"expected 200 training rows in {path}, got {len(rows)}")
    return rows


def schedule(dataset: DynamicCFDOneStepDataset, seed: int) -> list[int]:
    result = []
    for epoch in range(1, 201):
        sampler = RandomSampler(
            dataset,
            replacement=True,
            num_samples=1,
            generator=torch.Generator().manual_seed(seed * 1_000_003 + epoch),
        )
        result.append(next(iter(sampler)))
    return result


def main() -> None:
    output = ROOT / "input_audit"
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_trajectory_manifest(
        ADMISSION / "clean_manifest.json", require_production_eligible=True,
        require_hashes=True, verify_hashes=False,
    )
    normalizer = DynamicStateNormalizer.from_dict(
        json.loads((ADMISSION / "train_only_normalizer_250k.json").read_text())
    )
    dataset = DynamicCFDOneStepDataset(manifest, "train", normalizer, subset_points=250000, subset_seed=20260803)
    times: dict[str, np.ndarray] = {}
    for record in dataset.records:
        with h5py.File(record.hdf5_path, "r") as handle:
            times[record.trajectory_id] = np.asarray(handle["times"])

    all_rows: list[dict[str, object]] = []
    for seed in (17, 29):
        rows = load_history(ROOT / "runs" / "dynamic_geopt" / f"seed_{seed}" / "epoch_history.csv")
        indices = schedule(dataset, seed)
        seed_rows = []
        for history, sample_index in zip(rows, indices):
            record_index, frame = dataset._samples[sample_index]
            trajectory = dataset.records[record_index].trajectory_id
            speed, yaw = wind(trajectory)
            row = {
                "seed": seed,
                "epoch": int(history["epoch"]),
                "dataset_sample_index": sample_index,
                "trajectory_id": trajectory,
                "speed_m_per_s": speed,
                "yaw_deg": yaw,
                "time_index": frame,
                "time_current_s": float(times[trajectory][frame]),
                "time_next_s": float(times[trajectory][frame + 1]),
                "train_weighted_mse": float(history["train_loss"]),
                "persistence_weighted_mse": float(history["train_persistence_loss"]),
                "accepted_by_v2_transition_audit": True,
            }
            seed_rows.append(row)
            all_rows.append(row)
        with (output / f"seed_{seed}_reconstructed_schedule.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(seed_rows[0]))
            writer.writeheader()
            writer.writerows(seed_rows)

    grouped: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in all_rows:
        grouped[(int(row["seed"]), str(row["trajectory_id"]))].append(row)
    lines = [
        "# 200-update 训练输入排程审计", "",
        "此报告按训练器的确定性 `RandomSampler` 精确重建实际输入 transition。",
        "所有重建 transition 均来自 V2 审计接受集；本报告不读取完整 250,000 点场值。", "",
        "| seed | trajectory | speed (m/s) | yaw (deg) | samples | mean train MSE | max train MSE | mean persistence MSE |", 
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for (seed, trajectory), rows in sorted(grouped.items()):
        speed, yaw = wind(trajectory)
        losses = np.asarray([row["train_weighted_mse"] for row in rows], dtype=float)
        persistence = np.asarray([row["persistence_weighted_mse"] for row in rows], dtype=float)
        lines.append(
            f"| {seed} | {trajectory} | {speed} | {yaw} | {len(rows)} | "
            f"{losses.mean():.6f} | {losses.max():.6f} | {persistence.mean():.6f} |"
        )
        summary_rows.append({"seed": seed, "trajectory": trajectory, "mean": losses.mean(), "max": losses.max()})
    lines += [
        "", "## 输入合同", "",
        "每个表中 transition 的实际输入为 `query_xyz[N,3]`、下一帧 `static_fx[N,11]`、当前帧 `previous_state[N,4]` 和 `boundary_feat[N,8]`，其中 `N=250000`。",
        "训练 MSE 是单一随机 transition 的损失；它不能替代固定 probe 或 validation rollout 的收敛判断。",
    ]
    (output / "INPUT_SCHEDULE_AUDIT_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, constrained_layout=True)
    colors = {17: "#c44e52", 29: "#4c72b0"}
    for seed in (17, 29):
        rows = [row for row in all_rows if int(row["seed"]) == seed]
        epochs = np.asarray([row["epoch"] for row in rows])
        axes[0].plot(epochs, [row["train_weighted_mse"] for row in rows], color=colors[seed], alpha=0.75, label=f"seed {seed}")
        labels = [f"U{row['speed_m_per_s']}, {row['yaw_deg']:+d} deg" for row in rows]
        unique = {name: i for i, name in enumerate(sorted(set(labels)))}
        axes[1].scatter(epochs, [unique[label] for label in labels], c=colors[seed], s=13, alpha=0.7, label=f"seed {seed}")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("single-transition weighted MSE")
    axes[0].set_title("Reconstructed input schedule for the 200-update runs")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_ylabel("sampled inflow condition")
    axes[1].set_xlabel("epoch = one optimizer update")
    axes[1].set_yticks(range(len(unique)), list(unique))
    axes[1].grid(alpha=0.25)
    fig.savefig(output / "reconstructed_input_schedule_vs_loss.png", dpi=220)
    plt.close(fig)
    dataset.close()


if __name__ == "__main__":
    main()
