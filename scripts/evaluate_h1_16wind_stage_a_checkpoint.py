#!/usr/bin/env python3
"""Run four-wind 199-step test rollouts for a Stage A pilot/formal checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
)
from dynamic_cfd.graph_baselines import build_graph_model
from models.DynamicTransolver import Model
from train_dynamic_cfd_v0 import (
    PersistenceModel,
    rollout_split,
    write_json_atomic,
)


DEFAULT_PERSISTENCE_CACHE = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_deferred_test_rollouts_20260816/persistence_full_cycle_rollout.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--persistence-cache", type=Path, default=DEFAULT_PERSISTENCE_CACHE)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_manifest = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    training_summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(args.run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=True)
    normalizer = DynamicStateNormalizer.from_dict(
        json.loads(args.normalizer.read_text(encoding="utf-8"))
    )
    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=False,
    )
    points = int(run_manifest["points"])
    subset_seed = int(run_manifest.get("subset_seed", 20260803))
    datasets = {
        split: DynamicCFDOneStepDataset(
            manifest,
            split,
            normalizer,
            subset_points=points,
            subset_seed=subset_seed,
        )
        for split in ("train", "test")
    }
    architecture = Namespace(**run_manifest["model"])
    if run_manifest["model_name"] == "dynamic_transolver":
        model = Model(architecture)
    else:
        model = build_graph_model(
            datasets["train"][0]["query_xyz"].numpy(),
            model=run_manifest["model_name"],
            k=16,
            hidden=96,
            processors=3,
        )
    device = torch.device(args.device)
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    test_rollout = rollout_split(model, datasets["test"], device, max_steps=None)
    cache_metadata = {
        "manifest_sha256": run_manifest["manifest_sha256"],
        "normalizer_sha256": run_manifest["normalizer_source"]["sha256"],
        "points": points,
        "subset_seed": subset_seed,
    }
    if args.persistence_cache.is_file():
        cached = json.loads(args.persistence_cache.read_text(encoding="utf-8"))
        if cached.get("metadata") != cache_metadata:
            raise RuntimeError("persistence cache metadata does not match this evaluation")
        persistence = cached["persistence_full_cycle_rollout"]
    else:
        persistence = rollout_split(
            PersistenceModel().to(device),
            datasets["test"],
            device,
            max_steps=None,
        )
        write_json_atomic(
            args.persistence_cache,
            {
                "metadata": cache_metadata,
                "persistence_full_cycle_rollout": persistence,
            },
        )

    summary = {
        "status": "completed",
        "protocol": run_manifest.get("protocol"),
        "model_name": run_manifest["model_name"],
        "initialization": run_manifest["initialization"],
        "seed": run_manifest["seed"],
        "updates_completed": int(training_summary["updates_completed"]),
        "best_update": int(checkpoint.get("optimizer_update", training_summary["best_update"])),
        "best_validation_199_relative_l2": float(
            training_summary.get("best_validation_199_relative_l2")
        ),
        "test_full_cycle_rollout": test_rollout,
        "persistence_full_cycle_rollout": persistence,
    }
    output = args.output or (args.run_dir / "stage_a_test_evaluation.json")
    write_json_atomic(output, summary)
    for dataset in datasets.values():
        dataset.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
