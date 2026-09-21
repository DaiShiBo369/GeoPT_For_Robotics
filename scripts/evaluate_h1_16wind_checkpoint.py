#!/usr/bin/env python3
"""Run the deferred full-cycle test evaluation for one trained H1 16-wind run."""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data_provider.dynamic_cfd import DynamicCFDOneStepDataset, DynamicStateNormalizer, load_trajectory_manifest
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import run_one_step_epoch
from train_dynamic_cfd_v0 import PersistenceModel, rollout_split, write_json_atomic
from models.DynamicTransolver import Model


DEFAULT_PERSISTENCE_CACHE = Path(
    "/essfs10/daishibo/data/geopt_dynamic_cfd_runs/"
    "h1_16wind_deferred_test_rollouts_20260816/persistence_full_cycle_rollout.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--persistence-cache", type=Path, default=DEFAULT_PERSISTENCE_CACHE)
    parser.add_argument(
        "--rollout-only",
        action="store_true",
        help="Skip teacher-forced one-step test evaluation and run full-cycle rollouts only.",
    )
    args = parser.parse_args()

    run_manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    training_summary = json.loads((args.run_dir / "summary.json").read_text())
    checkpoint = torch.load(args.run_dir / "checkpoint_best.pt", map_location=args.device, weights_only=True)
    normalizer = DynamicStateNormalizer.from_dict(json.loads(args.normalizer.read_text()))
    manifest = load_trajectory_manifest(args.manifest, require_production_eligible=True, require_hashes=True, verify_hashes=False)
    points = int(run_manifest["points"])
    subset_seed = int(run_manifest.get("subset_seed", 20260803))
    datasets = {
        split: DynamicCFDOneStepDataset(
            manifest, split, normalizer,
            subset_points=points, subset_seed=subset_seed,
        )
        for split in ("train", "test")
    }
    architecture = Namespace(**run_manifest["model"])
    if run_manifest["model_name"] == "dynamic_transolver":
        model = Model(architecture)
    else:
        model = build_graph_model(datasets["train"][0]["query_xyz"].numpy(), model=run_manifest["model_name"], k=16, hidden=96, processors=3)
    device = torch.device(args.device)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    test_one_step = None
    if not args.rollout_only:
        print("running teacher-forced test one-step evaluation", flush=True)
        test_loader = DataLoader(datasets["test"], batch_size=1, shuffle=False, num_workers=0)
        test_one_step = run_one_step_epoch(model, test_loader, device)
    print("running four full-cycle test rollouts", flush=True)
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
        print(f"reused persistence cache: {args.persistence_cache}", flush=True)
    else:
        print("running persistence full-cycle test rollouts", flush=True)
        persistence = rollout_split(PersistenceModel().to(device), datasets["test"], device, max_steps=None)
        write_json_atomic(args.persistence_cache, {
            "metadata": cache_metadata,
            "persistence_full_cycle_rollout": persistence,
        })
    summary = {
        "status": "completed",
        "evaluation_mode": "full_cycle_rollout_only" if args.rollout_only else "full_test_evaluation",
        "epochs_completed": int(training_summary["epochs_completed"]),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_rollout_relative_l2": float(checkpoint["validation_rollout_relative_l2_smoothed"]),
        "test_one_step": test_one_step,
        "test_full_cycle_rollout": test_rollout,
        "persistence_full_cycle_rollout": persistence,
    }
    write_json_atomic(args.run_dir / "summary.json", summary)
    write_json_atomic(args.run_dir / "final_evaluation.json", summary)
    for dataset in datasets.values():
        dataset.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
