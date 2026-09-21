#!/usr/bin/env python3
"""Plot completed training histories while final full-cycle tests are still running."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_fullpoint_200update_underfit_v2")
OUT = ROOT / "figures"
MODELS = {
    "dynamic_geopt": ("DynamicTransolver + GeoPT", "#c44e52"),
    "dynamic_scratch": ("DynamicTransolver scratch", "#8172b3"),
    "mgn_knn": ("MGN-kNN", "#4c72b0"),
    "sdf_gns": ("SDF-GNS", "#55a868"),
}
SEEDS = (17, 29)


def history(model: str, seed: int) -> list[dict[str, str]]:
    path = ROOT / "runs" / model / f"seed_{seed}" / "epoch_history.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 200:
        raise ValueError(f"expected 200 rows in {path}, got {len(rows)}")
    return rows


def values(rows: list[dict[str, str]], key: str) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for row in rows:
        if row[key] not in ("", "None"):
            x.append(int(row["epoch"]))
            y.append(float(row[key]))
    return np.asarray(x), np.asarray(y)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    for model, (label, color) in MODELS.items():
        for index, seed in enumerate(SEEDS):
            rows = history(model, seed)
            epochs, train = values(rows, "train_loss")
            axes[0].plot(
                epochs, train, color=color, alpha=0.46, linewidth=1.2,
                linestyle=("-" if seed == 17 else "--"),
                label=f"{label}, seed {seed}",
            )
            val_epochs, val_l2 = values(rows, "validation_rollout_relative_l2")
            axes[1].plot(
                val_epochs, val_l2, color=color, marker="o", markersize=4,
                linewidth=1.7, linestyle=("-" if seed == 17 else "--"),
                label=f"{label}, seed {seed}",
            )

    axes[0].set_title("Training objective")
    axes[0].set_xlabel("Epoch = one optimizer update")
    axes[0].set_ylabel("Weighted one-step MSE")
    axes[0].grid(alpha=0.25)
    axes[0].set_yscale("log")
    axes[1].set_title("Validation autoregressive rollout")
    axes[1].set_xlabel("Epoch = one optimizer update")
    axes[1].set_ylabel("25-step relative L2")
    axes[1].set_xticks((50, 100, 150, 200))
    axes[1].grid(alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.3,
               bbox_to_anchor=(0.5, -0.13))
    fig.suptitle("H1 16-wind: full 250k points, deliberately underfit (200 updates)", fontsize=14)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"loss_curves_seed17_seed29.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
