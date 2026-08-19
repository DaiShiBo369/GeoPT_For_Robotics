#!/usr/bin/env python3
"""Stage A of the H1 16-wind multistage protocol.

Teacher-forced one-step updates inside the frozen no-replacement 25-step
windows. The loss can be raw or wind-balanced, the train probe is fixed, and
checkpoints are selected from multi-horizon validation rollouts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
    validate_trajectory_hdf5,
)
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import (
    rollout_trajectory,
    run_one_step_epoch,
    weighted_masked_mse,
)
from models.DynamicTransolver import Model, load_geopt_backbone
from train_dynamic_cfd_v0 import (
    DEFAULT_GEOPT_SHA256,
    PersistenceModel,
    load_admission_audit,
    load_wind_loss_scales,
    make_model_args,
    seed_everything,
    sha256_file,
    synchronize,
    write_history_csv,
    write_json_atomic,
)


VALIDATION_HORIZONS = (25, 50, 100, 199)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--admission-audit", type=Path, required=True)
    parser.add_argument("--normalizer-path", type=Path, required=True)
    parser.add_argument("--wind-loss-scales", type=Path, required=True)
    parser.add_argument("--window-manifest", type=Path, required=True)
    parser.add_argument("--probe-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        choices=("dynamic_transolver", "mgn_knn", "sdf_gns"),
        default="dynamic_transolver",
    )
    parser.add_argument(
        "--initialization",
        choices=("geopt_pretrained", "from_scratch"),
        required=True,
    )
    parser.add_argument("--pretrained-checkpoint", type=Path)
    parser.add_argument("--pretrained-sha256", default=DEFAULT_GEOPT_SHA256)
    parser.add_argument("--points", type=int, default=250000)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--total-updates", type=int, default=3000)
    parser.add_argument(
        "--loss-mode",
        choices=("raw", "balanced"),
        default="balanced",
        help="optimize raw MSE or the frozen per-wind balanced MSE",
    )
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--u-ref", type=float, default=8.0)
    parser.add_argument("--l-ref", type=float, required=True)
    parser.add_argument("--p-farfield-kinematic", type=float, default=0.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--probe-at-zero", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probe-every", type=int, default=100)
    parser.add_argument("--validation-25-every", type=int, default=100)
    parser.add_argument("--validation-mid-every", type=int, default=250)
    parser.add_argument("--validation-full-every", type=int, default=500)
    parser.add_argument("--final-validation", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def load_stage0_artifacts(
    window_path: Path,
    probe_path: Path,
    manifest_sha256: str,
    normalizer_sha256: str,
    train_trajectory_ids: list[str],
    total_updates: int,
) -> tuple[dict, dict, list[dict]]:
    window_payload = json.loads(window_path.read_text(encoding="utf-8"))
    probe_payload = json.loads(probe_path.read_text(encoding="utf-8"))
    if window_payload.get("schema_version") != 1 or probe_payload.get("schema_version") != 1:
        raise ValueError("stage-0 manifests must use schema_version 1")
    if window_payload.get("clean_manifest", {}).get("sha256") != manifest_sha256:
        raise ValueError("window manifest clean_manifest sha256 does not match --manifest")
    if probe_payload.get("clean_manifest", {}).get("sha256") != manifest_sha256:
        raise ValueError("probe manifest clean_manifest sha256 does not match --manifest")
    if window_payload.get("normalizer", {}).get("sha256") != normalizer_sha256:
        raise ValueError("window manifest normalizer sha256 does not match --normalizer-path")
    if probe_payload.get("normalizer", {}).get("sha256") != normalizer_sha256:
        raise ValueError("probe manifest normalizer sha256 does not match --normalizer-path")
    if list(window_payload.get("train_trajectories", [])) != train_trajectory_ids:
        raise ValueError("window manifest train trajectories do not match --manifest")
    flat = window_payload.get("flat_schedule")
    if not isinstance(flat, list) or len(flat) < total_updates:
        raise ValueError("window manifest flat_schedule is shorter than total-updates")
    probes = probe_payload.get("probes")
    if not isinstance(probes, list) or len(probes) != 2 * len(train_trajectory_ids):
        raise ValueError("probe manifest does not contain 20 train probes")
    if {probe["trajectory_id"] for probe in probes} != set(train_trajectory_ids):
        raise ValueError("probe manifest trajectories do not match --manifest")
    return window_payload, probe_payload, flat[:total_updates]


def group_windows(flat_schedule: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for entry in flat_schedule:
        if not groups or groups[-1][-1]["window_id"] != entry["window_id"]:
            groups.append([])
        groups[-1].append(entry)
    return groups


def evaluate_train_probe(
    model: torch.nn.Module,
    dataset: DynamicCFDOneStepDataset,
    probes: list[dict],
    device: torch.device,
    wind_weights: dict[str, float],
) -> dict:
    model.eval()
    raw_values, balanced_values, ratio_values = [], [], []
    per_wind_values: dict[str, list[float]] = {}
    per_wind_balanced: dict[str, list[float]] = {}
    per_wind_ratio: dict[str, list[float]] = {}
    with torch.no_grad():
        for probe in probes:
            sample = dataset[probe["sample_index"]]
            batch = {
                key: sample[key].unsqueeze(0).to(device)
                for key in (
                    "query_xyz",
                    "static_fx",
                    "previous_state",
                    "boundary_feat",
                    "target_state",
                    "loss_mask",
                    "loss_weight",
                )
            }
            prediction = model(
                batch["query_xyz"],
                batch["static_fx"],
                batch["previous_state"],
                batch["boundary_feat"],
            )
            raw = float(
                weighted_masked_mse(
                    prediction,
                    batch["target_state"],
                    batch["loss_mask"],
                    batch["loss_weight"],
                )
            )
            persistence = float(
                weighted_masked_mse(
                    batch["previous_state"],
                    batch["target_state"],
                    batch["loss_mask"],
                    batch["loss_weight"],
                )
            )
            weight = wind_weights[probe["trajectory_id"]]
            balanced = raw * weight
            ratio = raw / persistence
            raw_values.append(raw)
            balanced_values.append(balanced)
            ratio_values.append(ratio)
            per_wind_values.setdefault(probe["trajectory_id"], []).append(raw)
            per_wind_balanced.setdefault(probe["trajectory_id"], []).append(balanced)
            per_wind_ratio.setdefault(probe["trajectory_id"], []).append(ratio)
    return {
        "raw_mse_mean": float(np.mean(raw_values)),
        "balanced_mse_mean": float(np.mean(balanced_values)),
        "raw_over_persistence_mean": float(np.mean(ratio_values)),
        "per_wind": {
            trajectory_id: {
                "raw_mse_mean": float(np.mean(per_wind_values[trajectory_id])),
                "balanced_mse_mean": float(np.mean(per_wind_balanced[trajectory_id])),
                "raw_over_persistence_mean": float(np.mean(per_wind_ratio[trajectory_id])),
            }
            for trajectory_id in per_wind_values
        },
    }


def first_worse_step(model_values: list[float], persistence_values: list[float]) -> int | None:
    worse = [
        index + 1
        for index, (model_value, persistence_value) in enumerate(
            zip(model_values, persistence_values)
        )
        if model_value > persistence_value
    ]
    return None if not worse else worse[0]


def evaluate_validation(
    model: torch.nn.Module,
    dataset: DynamicCFDOneStepDataset,
    device: torch.device,
    horizons: list[int],
    persistence_cache: dict[int, list[dict]],
) -> dict[int, dict]:
    model.eval()
    results: dict[int, dict] = {}
    with torch.no_grad():
        for horizon in horizons:
            if horizon not in persistence_cache:
                persistence_model = PersistenceModel().to(device)
                persistence_cache[horizon] = [
                    rollout_trajectory(
                        persistence_model,
                        dataset,
                        record.trajectory_id,
                        device,
                        max_steps=horizon,
                    )
                    for record in dataset.records
                ]
            rollouts = [
                rollout_trajectory(
                    model,
                    dataset,
                    record.trajectory_id,
                    device,
                    max_steps=horizon,
                )
                for record in dataset.records
            ]
            crossing: list[int | None] = []
            for rollout, persistence_rollout in zip(rollouts, persistence_cache[horizon]):
                crossing.append(
                    first_worse_step(
                        rollout["per_step_relative_l2"],
                        persistence_rollout["per_step_relative_l2"],
                    )
                )
            results[horizon] = {
                "relative_l2_mean": float(
                    np.mean([rollout["relative_l2_mean"] for rollout in rollouts])
                ),
                "relative_l2_final_mean": float(
                    np.mean([rollout["relative_l2_final"] for rollout in rollouts])
                ),
                "first_worse_step": crossing,
                "trajectories": rollouts,
            }
    return results


def validate_args(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.total_updates <= 0 or args.probe_every <= 0:
        raise ValueError("total-updates and probe-every must be positive")
    if args.l_ref is None or args.l_ref <= 0 or args.u_ref <= 0:
        raise ValueError("l-ref and u-ref must be positive")
    if args.initialization == "geopt_pretrained":
        if args.model != "dynamic_transolver" or args.pretrained_checkpoint is None:
            raise ValueError("GeoPT initialization requires dynamic_transolver and a checkpoint")


def main() -> None:
    args = parse_args()
    validate_args(args)
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    admission_audit = load_admission_audit(args.admission_audit, args.manifest)
    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=False,
    )
    shapes = [
        validate_trajectory_hdf5(record.hdf5_path, validate_values=False)
        for record in manifest.records
    ]
    state_dims = {shape.state_dim for shape in shapes}
    if len(state_dims) != 1:
        raise ValueError(f"all trajectories must use one state dimension, got {state_dims}")
    state_dim = state_dims.pop()
    normalizer = DynamicStateNormalizer.from_dict(
        json.loads(args.normalizer_path.read_text(encoding="utf-8"))
    )
    if normalizer.state_dim != state_dim:
        raise ValueError("frozen normalizer state dimension does not match dataset")
    normalizer_source = {
        "path": str(args.normalizer_path.resolve()),
        "sha256": sha256_file(args.normalizer_path),
    }
    manifest_sha256 = sha256_file(args.manifest)
    train_trajectory_ids = [
        record.trajectory_id
        for record in manifest.records_for_split("train", require_production_eligible=True)
    ]
    wind_weights, wind_scales, wind_scales_record = load_wind_loss_scales(
        args.wind_loss_scales,
        manifest_sha256=manifest_sha256,
        normalizer_sha256=normalizer_source["sha256"],
        train_trajectory_ids=train_trajectory_ids,
    )
    if args.loss_mode == "raw":
        wind_weights = {trajectory_id: 1.0 for trajectory_id in train_trajectory_ids}
    window_payload, probe_payload, flat_schedule = load_stage0_artifacts(
        args.window_manifest,
        args.probe_manifest,
        manifest_sha256,
        normalizer_source["sha256"],
        train_trajectory_ids,
        args.total_updates,
    )

    datasets = {
        split: DynamicCFDOneStepDataset(
            manifest,
            split,
            normalizer,
            subset_points=args.points,
            subset_seed=args.subset_seed,
        )
        for split in ("train", "validation")
    }
    device = torch.device(args.device)
    architecture = make_model_args(args, state_dim)
    if args.model == "dynamic_transolver":
        model = Model(architecture)
    else:
        model = build_graph_model(
            datasets["train"][0]["query_xyz"].numpy(),
            model=args.model,
            k=16,
            hidden=96,
            processors=3,
        )
    load_manifest = None
    if args.initialization == "geopt_pretrained":
        load_manifest = load_geopt_backbone(
            model,
            args.pretrained_checkpoint,
            expected_sha256=args.pretrained_sha256,
        )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    persistence_cache: dict[int, list[dict]] = {}

    run_manifest = {
        "protocol": "h1_16wind_full_training_multistage_v1_stage_a",
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_sha256,
        "data_admission_audit": admission_audit,
        "normalizer_source": normalizer_source,
        "wind_loss_scales": wind_scales_record,
        "window_manifest": {
            "path": str(args.window_manifest.resolve()),
            "sha256": sha256_file(args.window_manifest),
        },
        "probe_manifest": {
            "path": str(args.probe_manifest.resolve()),
            "sha256": sha256_file(args.probe_manifest),
        },
        "model_name": args.model,
        "initialization": args.initialization,
        "loss_mode": args.loss_mode,
        "checkpoint_load": load_manifest,
        "seed": args.seed,
        "points": args.points,
        "subset_seed": args.subset_seed,
        "state_dim": state_dim,
        "model": vars(architecture),
        "total_updates": args.total_updates,
        "window_size": int(window_payload["window_size"]),
        "schedule_seed": int(window_payload["schedule_seed"]),
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
        },
        "evaluation_schedule": {
            "probe_every_updates": args.probe_every,
            "validation_25_every": args.validation_25_every,
            "validation_mid_every": args.validation_mid_every,
            "validation_full_every": args.validation_full_every,
        },
    }
    write_json_atomic(args.output_dir / "run_manifest.json", run_manifest)

    history: list[dict] = []
    best_key: tuple[float, float, float] | None = None
    best_update = 0
    cumulative_seconds = 0.0
    probe_results: dict | None = None
    initial_train_probe: dict | None = None
    if args.probe_at_zero:
        probe_results = evaluate_train_probe(
            model, datasets["train"], probe_payload["probes"], device, wind_weights
        )
        initial_train_probe = probe_results

    for window_entries in group_windows(flat_schedule):
        sample_indices = [entry["sample_index"] for entry in window_entries]
        loader = DataLoader(
            Subset(datasets["train"], sample_indices),
            batch_size=1,
            shuffle=False,
            num_workers=0,
        )
        synchronize(device)
        started = time.perf_counter()
        train_metrics = run_one_step_epoch(
            model,
            loader,
            device,
            optimizer,
            max_grad_norm=args.max_grad_norm,
            record_transition_metadata=True,
            wind_loss_weights=wind_weights,
            wind_loss_scales=wind_scales,
        )
        synchronize(device)
        elapsed = time.perf_counter() - started
        cumulative_seconds += elapsed
        for entry, transition in zip(window_entries, train_metrics["transitions"]):
            optimizer_update = int(entry["optimizer_update"])
            validation_results: dict[int, dict] | None = None
            if (
                optimizer_update % args.validation_25_every == 0
                or optimizer_update % args.validation_mid_every == 0
                or optimizer_update % args.validation_full_every == 0
                or (args.final_validation and optimizer_update == args.total_updates)
            ):
                horizons = []
                if optimizer_update % args.validation_25_every == 0:
                    horizons.append(25)
                if optimizer_update % args.validation_mid_every == 0:
                    horizons.extend((50, 100))
                if (
                    optimizer_update % args.validation_full_every == 0
                    or (args.final_validation and optimizer_update == args.total_updates)
                ):
                    horizons.append(199)
                validation_results = evaluate_validation(
                    model,
                    datasets["validation"],
                    device,
                    horizons,
                    persistence_cache,
                )
                if 199 in validation_results:
                    full = validation_results[199]
                    mid = validation_results.get(100, {}).get("relative_l2_mean", float("inf"))
                    crossing_values = [
                        (args.validation_25_every + 1)
                        if value is None
                        else value
                        for value in full["first_worse_step"]
                    ]
                    crossing_score = -float(np.mean(crossing_values))
                    candidate = (full["relative_l2_mean"], mid, crossing_score)
                    if best_key is None or candidate < best_key:
                        best_key = candidate
                        best_update = optimizer_update
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "normalizer": normalizer.to_dict(),
                                "run_manifest": run_manifest,
                                "optimizer_update": optimizer_update,
                                "validation": validation_results,
                            },
                            args.output_dir / "checkpoint_best.pt",
                        )
            probe_checked_this_update = False
            if optimizer_update % args.probe_every == 0:
                probe_results = evaluate_train_probe(
                    model, datasets["train"], probe_payload["probes"], device, wind_weights
                )
                probe_checked_this_update = True
            row = {
                "optimizer_update": optimizer_update,
                "data_pass": int(entry["data_pass"]),
                "round": int(entry["round"]),
                "window_id": entry["window_id"],
                "window_step": int(entry["window_step"]),
                "trajectory_id": transition["trajectory_id"],
                "time_index": int(transition["time_index"]),
                "sample_index": int(transition["sample_index"]),
                "train_loss_raw": transition["loss_raw"],
                "train_loss_balanced": transition["loss_balanced"],
                "train_persistence_loss": transition["loss_persistence"],
                "train_loss_over_persistence": transition["loss_over_persistence"],
                "train_wind_loss_scale": transition["wind_loss_scale"],
                "train_wind_loss_weight": transition["wind_loss_weight"],
                "train_probe_checked": probe_checked_this_update,
                "train_probe_raw_mse": (
                    None
                    if not probe_checked_this_update or probe_results is None
                    else probe_results["raw_mse_mean"]
                ),
                "train_probe_balanced_mse": (
                    None
                    if not probe_checked_this_update or probe_results is None
                    else probe_results["balanced_mse_mean"]
                ),
                "train_probe_ratio": (
                    None
                    if not probe_checked_this_update or probe_results is None
                    else probe_results["raw_over_persistence_mean"]
                ),
                "validation_25_relative_l2": (
                    None
                    if validation_results is None or 25 not in validation_results
                    else validation_results[25]["relative_l2_mean"]
                ),
                "validation_50_relative_l2": (
                    None
                    if validation_results is None or 50 not in validation_results
                    else validation_results[50]["relative_l2_mean"]
                ),
                "validation_100_relative_l2": (
                    None
                    if validation_results is None or 100 not in validation_results
                    else validation_results[100]["relative_l2_mean"]
                ),
                "validation_199_relative_l2": (
                    None
                    if validation_results is None or 199 not in validation_results
                    else validation_results[199]["relative_l2_mean"]
                ),
                "validation_199_first_worse_step": (
                    None
                    if validation_results is None or 199 not in validation_results
                    else validation_results[199]["first_worse_step"]
                ),
                "update_seconds": elapsed / len(window_entries),
                "cumulative_seconds": cumulative_seconds,
                "peak_cuda_memory_allocated_mb": (
                    None
                    if device.type != "cuda"
                    else float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
                ),
            }
            history.append(row)
            if len(history) % 25 == 0 or optimizer_update == args.total_updates:
                write_json_atomic(args.output_dir / "history.json", history)
            write_history_csv(args.output_dir / "update_history.csv", history)
            print(json.dumps(row, sort_keys=True), flush=True)
            if not all(
                np.isfinite(value)
                for value in row.values()
                if isinstance(value, (int, float))
            ):
                raise RuntimeError(f"non-finite Stage A metric at update {optimizer_update}")

    first_pass_samples = {
        int(entry["sample_index"])
        for entry in flat_schedule
        if int(entry["data_pass"]) == 1
    }
    coverage_complete = first_pass_samples == set(range(len(datasets["train"])))
    summary = {
        "status": "stage_a_completed",
        "updates_completed": len(history),
        "best_update": best_update,
        "best_validation_199_relative_l2": None if best_key is None else best_key[0],
        "first_pass_coverage_complete": coverage_complete,
        "first_pass_unique_samples": len(first_pass_samples),
        "initial_train_probe": initial_train_probe,
        "final_train_probe": probe_results,
    }
    write_json_atomic(args.output_dir / "summary.json", summary)
    for dataset in datasets.values():
        dataset.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
