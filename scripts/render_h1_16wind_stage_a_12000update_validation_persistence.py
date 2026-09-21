#!/usr/bin/env python3
"""Compute and plot the persistence per-step absolute MSE on the validation set.

Persistence = the first input frame state is reused as the prediction for every
later rollout step (exactly the pipeline's PersistenceModel inside
rollout_trajectory). The plotted loss is the same weighted masked MSE
(normalized state space) that validation used for the model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager


REPO_ROOT = Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import (  # noqa: E402
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
)
from dynamic_cfd.training import rollout_trajectory  # noqa: E402


DEFAULT_MANIFEST = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_fullpoint_epoch_budget_v1/admission/clean_manifest.json"
)
DEFAULT_NORMALIZER = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_fullpoint_epoch_budget_v1/admission/train_only_normalizer_250k.json"
)
DEFAULT_OUTPUT = REPO_ROOT / "docs/figures/h1_16wind_stage_a_3000update_20260818"
FONT_CANDIDATES = (
    REPO_ROOT / "docs/assets/fonts/NotoSansCJKsc-Regular.otf",
    Path("/essfs10/daishibo/workspaces/geopt-dynamic-cfd-30k-1000e/docs/assets/fonts/NotoSansCJKsc-Regular.otf"),
)


class PersistenceModel(torch.nn.Module):
    def forward(self, query_xyz, static_fx, previous_state, boundary_feat):
        del query_xyz, static_fx, boundary_feat
        return previous_state


def configure_font() -> None:
    font_path = next((path for path in FONT_CANDIDATES if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("NotoSansCJKsc-Regular.otf was not found")
    font_manager.fontManager.addfont(font_path)
    family = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--normalizer-path", type=Path, default=DEFAULT_NORMALIZER)
    parser.add_argument("--points", type=int, default=250000)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--max-steps", type=int, default=199)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_font()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=False,
    )
    normalizer = DynamicStateNormalizer.from_dict(
        json.loads(args.normalizer_path.read_text(encoding="utf-8"))
    )
    dataset = DynamicCFDOneStepDataset(
        manifest,
        "validation",
        normalizer,
        subset_points=args.points,
        subset_seed=args.subset_seed,
    )
    model = PersistenceModel()
    device = torch.device("cpu")

    rollouts = [
        rollout_trajectory(model, dataset, record.trajectory_id, device, max_steps=args.max_steps)
        for record in dataset.records
    ]
    trajectory_ids = [rollout["trajectory_id"] for rollout in rollouts]
    steps = np.arange(1, args.max_steps + 1)
    per_step = np.stack([np.asarray(rollout["per_step_mse"]) for rollout in rollouts])
    mean_curve = per_step.mean(axis=0)

    with (output_dir / "stage_a_3000update_validation_persistence_per_step.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["rollout_step"] + list(trajectory_ids) + ["mean"])
        for index, step in enumerate(steps):
            writer.writerow([int(step)] + [f"{value:.10g}" for value in per_step[:, index]] + [f"{mean_curve[index]:.10g}"])

    summary = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "definition": "persistence: the first input frame state is reused as the prediction "
                      "for every later rollout step",
        "mse_definition": "weighted masked channel MSE in normalized state space "
                          "(same as rollout_trajectory.per_step_mse during training validation)",
        "validation_trajectories": trajectory_ids,
        "max_steps": args.max_steps,
        "points": args.points,
        "subset_seed": args.subset_seed,
        "per_step_mse_mean_final": float(mean_curve[-1]),
        "per_step_mse_mean_step1": float(mean_curve[0]),
        "per_trajectory": [
            {
                "trajectory_id": rollout["trajectory_id"],
                "mse_mean": rollout["mse_mean"],
                "mse_final": rollout["per_step_mse"][-1],
            }
            for rollout in rollouts
        ],
    }
    (output_dir / "stage_a_3000update_validation_persistence_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    colors = ("#D55E00", "#0072B2")
    figure, axis = plt.subplots(figsize=(11.0, 5.8), constrained_layout=True)
    for rollout, color in zip(rollouts, colors):
        axis.plot(
            steps,
            rollout["per_step_mse"],
            color=color,
            linewidth=1.8,
            label=f"{rollout['trajectory_id']}（末步 {rollout['per_step_mse'][-1]:.5f}）",
        )
    axis.plot(steps, mean_curve, color="#42484F", linewidth=2.2, linestyle="--",
              label=f"两条 validation 风况均值（末步 {mean_curve[-1]:.5f}）")
    axis.set_yscale("log")
    axis.set_xlabel("rollout step")
    axis.set_ylabel("weighted masked MSE（归一化状态空间）")
    axis.set_title(
        "Validation 199-step rollout：persistence 绝对 loss（第一帧作为后续输出）",
        fontweight="bold",
    )
    axis.grid(color="#D7DDE5", linewidth=0.65, alpha=0.70)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, fontsize=9)
    figure.savefig(output_dir / "stage_a_3000update_validation_persistence_absolute_mse_zh.png",
                   dpi=220, bbox_inches="tight")
    figure.savefig(output_dir / "stage_a_3000update_validation_persistence_absolute_mse_zh.pdf",
                   bbox_inches="tight")
    plt.close(figure)

    manifest_path = output_dir / "stage_a_3000update_manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        figure_name = "stage_a_3000update_validation_persistence_absolute_mse_zh.png"
        if figure_name not in payload.setdefault("figures", []):
            payload["figures"].append(figure_name)
            payload["figures"].sort()
        payload.setdefault("validation_persistence", summary)
        manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "trajectories": trajectory_ids,
                "mse_mean_step1": float(mean_curve[0]),
                "mse_mean_final": float(mean_curve[-1]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
