#!/usr/bin/env python3
"""Plot the completed H1 MGN/SDF-GNS diagnostic pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_history(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "epoch": np.asarray([int(row["epoch"]) for row in rows]),
        "loss": np.asarray([float(row["loss"]) for row in rows]),
        "seconds": np.asarray([float(row["elapsed_s"]) for row in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mgn-dir", type=Path, required=True)
    parser.add_argument("--sdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    mgn_history = read_history(args.mgn_dir / "history.csv")
    sdf_history = read_history(args.sdf_dir / "history.csv")
    mgn = json.loads((args.mgn_dir / "unified_metrics.json").read_text(encoding="utf-8"))
    sdf = json.loads((args.sdf_dir / "unified_metrics.json").read_text(encoding="utf-8"))

    blue, orange, gray, red = "#2474B5", "#D97828", "#737B84", "#B33A3A"
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    fig.suptitle(
        "H1 Dynamic CFD Graph Baseline Pilot",
        fontsize=18,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(mgn_history["epoch"], mgn_history["loss"], color=blue, linewidth=2.2, label="MGN-kNN")
    ax.plot(sdf_history["epoch"], sdf_history["loss"], color=orange, linewidth=2.2, label="SDF-GNS")
    ax.set_title("A. Teacher-forced training convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized masked MSE")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    labels = ["Persistence", "MGN-kNN", "SDF-GNS"]
    values = [
        mgn["persistence_one_step_relative_l2_mean"],
        mgn["one_step"]["relative_l2_mean"],
        sdf["one_step"]["relative_l2_mean"],
    ]
    bars = ax.bar(labels, values, color=[gray, blue, orange], width=0.62)
    ax.set_title("B. One-step prediction on the fitted trajectory")
    ax.set_ylabel("Weighted relative L2")
    ax.set_ylim(0, max(values) * 1.28)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004, f"{value:.3f}", ha="center")

    ax = axes[1, 0]
    horizons = np.asarray([1, 10, 25, 50, 100, 199])
    mgn_rollout = np.asarray([float(mgn["rollout"]["relative_l2_at_horizon"][str(h)]) for h in horizons])
    sdf_rollout = np.asarray([float(sdf["rollout"]["relative_l2_at_horizon"][str(h)]) for h in horizons])
    ax.plot(horizons, mgn_rollout, "o-", color=blue, linewidth=2.2, label="MGN-kNN")
    ax.plot(horizons, sdf_rollout, "s-", color=orange, linewidth=2.2, label="SDF-GNS")
    ax.axhline(1.0, color=red, linestyle="--", linewidth=1.4, label="relative L2 = 1")
    ax.set_title("C. Free autoregressive rollout")
    ax.set_xlabel("Rollout horizon")
    ax.set_ylabel("Weighted relative L2")
    ax.set_xticks(horizons)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    latency = [mgn["inference_ms_mean"], sdf["inference_ms_mean"]]
    bars = ax.bar(["MGN-kNN", "SDF-GNS"], latency, color=[blue, orange], width=0.56)
    ax.set_title("D. Single-frame model-forward cost")
    ax.set_ylabel("Latency (ms), 4,096 points")
    ax.set_ylim(0, max(latency) * 1.42)
    ax.grid(axis="y", alpha=0.25)
    training_hours = [mgn_history["seconds"].sum() / 3600, sdf_history["seconds"].sum() / 3600]
    for bar, value, hours in zip(bars, latency, training_hours):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.18, f"{value:.2f} ms", ha="center")
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * 0.48,
            f"211 MiB eval peak\n{hours:.2f} h training",
            color="white",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.002,
        "Diagnostic only: one H1 trajectory, random initialization, 4,096 points, 20 epochs. "
        "Checkpoints were trained before loss-weight correction; not a fair architecture benchmark.",
        ha="center",
        fontsize=9.5,
        color="#42474D",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
