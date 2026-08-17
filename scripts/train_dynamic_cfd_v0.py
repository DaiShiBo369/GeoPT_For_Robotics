from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import (
    DynamicCFDOneStepDataset,
    DynamicStateNormalizer,
    load_trajectory_manifest,
    validate_trajectory_hdf5,
)
from dynamic_cfd.training import rollout_trajectory, run_one_step_epoch
from dynamic_cfd.production import validate_production_contract
from dynamic_cfd.graph_baselines import build_graph_model
from models.DynamicTransolver import Model, load_geopt_backbone


DEFAULT_GEOPT_SHA256 = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


class PersistenceModel(torch.nn.Module):
    def forward(self, query_xyz, static_fx, previous_state, boundary_feat):
        del query_xyz, static_fx, boundary_feat
        return previous_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train V0 DynamicTransolver on production-eligible HDF5 trajectories"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--formal-config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model", choices=("dynamic_transolver", "mgn_knn", "sdf_gns"),
        default="dynamic_transolver",
    )
    parser.add_argument("--initialization", choices=("geopt_pretrained", "from_scratch"), required=True)
    parser.add_argument("--pretrained-checkpoint", type=Path)
    parser.add_argument("--pretrained-sha256", default=DEFAULT_GEOPT_SHA256)
    parser.add_argument(
        "--allow-unhashed-data",
        action="store_true",
        help="diagnostic-only escape hatch; formal runs require and verify every HDF5 hash",
    )
    parser.add_argument(
        "--admission-audit",
        type=Path,
        help="Passed data-admission JSON bound to this clean manifest.",
    )
    parser.add_argument(
        "--normalizer-path",
        type=Path,
        help="Frozen train-only normalizer JSON shared by an experiment matrix.",
    )
    parser.add_argument(
        "--wind-loss-scales",
        type=Path,
        help=(
            "Frozen per-wind median-persistence loss scales JSON "
            "(train_wind_loss_scales.json); activates L_balanced = w_c * L_raw."
        ),
    )
    parser.add_argument("--points", type=int, default=70000)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--early-stop-patience", type=int, default=60)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--early-stop-smoothing", type=int, default=1)
    parser.add_argument("--early-stop-min-relative-improvement", type=float, default=0.0)
    parser.add_argument("--validation-every", type=int, default=1)
    parser.add_argument(
        "--validation-one-step-samples",
        type=int,
        default=0,
        help="Fixed deterministic validation transitions for one-step MSE; 0 uses all.",
    )
    parser.add_argument(
        "--validate-first-epoch",
        action="store_true",
        help="Also run rollout validation after epoch 1; disabled by default for expensive full-point runs.",
    )
    parser.add_argument(
        "--steps-per-epoch", type=int, default=0,
        help="Random one-step updates per epoch; 0 scans all training transitions.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--validation-rollout-steps", type=int, default=100)
    parser.add_argument("--u-ref", type=float, default=1.3009608)
    parser.add_argument("--l-ref", type=float)
    parser.add_argument("--p-farfield-kinematic", type=float, default=0.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--skip-final-evaluation",
        action="store_true",
        help="Write the selected checkpoint and defer expensive full-cycle test rollout.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model_args(args: argparse.Namespace, state_dim: int) -> Namespace:
    return Namespace(
        fun_dim=11,
        space_dim=3,
        state_dim=state_dim,
        boundary_dim=8,
        n_hidden=args.hidden_dim,
        n_heads=args.heads,
        n_layers=args.layers,
        mlp_ratio=args.mlp_ratio,
        out_dim=state_dim,
        slice_num=args.slices,
        dropout=0.0,
        act="gelu",
        geotype="unstructured",
        shapelist=None,
        checkpoint=args.gradient_checkpointing,
        unified_pos=False,
    )


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_history_csv(path: Path, history: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rollout_split(model, dataset, device, max_steps: int | None) -> dict:
    trajectories = [
        rollout_trajectory(model, dataset, record.trajectory_id, device, max_steps=max_steps)
        for record in dataset.records
    ]
    return {
        "trajectories": trajectories,
        "relative_l2_mean": float(np.mean([row["relative_l2_mean"] for row in trajectories])),
        "relative_l2_final_mean": float(
            np.mean([row["relative_l2_final"] for row in trajectories])
        ),
        "channel_rmse_mean": np.mean(
            [row["channel_rmse"] for row in trajectories], axis=0
        ).tolist(),
        "channel_relative_l2_mean": np.mean(
            [row["channel_relative_l2"] for row in trajectories], axis=0
        ).tolist(),
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.epochs <= 0 or args.early_stop_patience <= 0 or args.min_epochs <= 0:
        raise ValueError("epochs, min-epochs, and early-stop-patience must be positive")
    if args.min_epochs > args.epochs or args.early_stop_smoothing <= 0:
        raise ValueError("min-epochs must not exceed epochs; smoothing must be positive")
    if args.validation_every <= 0 or args.steps_per_epoch < 0:
        raise ValueError("validation-every must be positive and steps-per-epoch non-negative")
    if args.validation_one_step_samples < 0:
        raise ValueError("validation-one-step-samples must be non-negative")
    if not 0.0 <= args.early_stop_min_relative_improvement < 1.0:
        raise ValueError("early-stop-min-relative-improvement must be in [0, 1)")
    if args.points <= 0 or args.batch_size <= 0 or args.validation_rollout_steps <= 0:
        raise ValueError("points, batch-size, and validation-rollout-steps must be positive")
    if args.l_ref is None or args.l_ref <= 0 or args.u_ref <= 0:
        raise ValueError("l-ref and u-ref must be positive")
    if args.initialization == "geopt_pretrained" and args.model != "dynamic_transolver":
        raise ValueError("GeoPT initialization applies only to dynamic_transolver")
    if args.initialization == "geopt_pretrained" and args.pretrained_checkpoint is None:
        raise ValueError("--pretrained-checkpoint is required for geopt_pretrained")
    if args.allow_unhashed_data and args.admission_audit is not None:
        raise ValueError("--allow-unhashed-data cannot be combined with --admission-audit")


def load_admission_audit(path: Path, manifest_path: Path) -> dict:
    """Validate a precomputed admission record before omitting repeated full-file hashing."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "passed":
        raise ValueError(f"data admission audit is not passed: {path}")
    actual = sha256_file(manifest_path)
    if payload.get("clean_manifest_sha256") != actual:
        raise ValueError("data admission audit does not match --manifest")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "clean_manifest_sha256": actual,
    }


def load_wind_loss_scales(
    path: Path,
    *,
    manifest_sha256: str,
    normalizer_sha256: str,
    train_trajectory_ids: list[str],
) -> tuple[dict[str, float], dict[str, float], dict]:
    """Validate the frozen wind-loss scales and return (weights, scales, record)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("wind loss scales schema_version must be 1")
    if payload.get("beta") != 1.0:
        raise ValueError("wind loss scales beta must be 1.0 for this ablation")
    if payload.get("clean_manifest", {}).get("sha256") != manifest_sha256:
        raise ValueError("wind loss scales clean_manifest sha256 does not match --manifest")
    if payload.get("normalizer", {}).get("sha256") != normalizer_sha256:
        raise ValueError("wind loss scales normalizer sha256 does not match --normalizer-path")
    wind_conditions = payload.get("wind_conditions")
    if not isinstance(wind_conditions, dict):
        raise ValueError("wind loss scales is missing wind_conditions")
    expected = set(train_trajectory_ids)
    present = set(wind_conditions)
    if present != expected:
        raise ValueError(
            "wind loss scales train winds do not match manifest: "
            f"missing={sorted(expected - present)} extra={sorted(present - expected)}"
        )
    weights: dict[str, float] = {}
    scales: dict[str, float] = {}
    for trajectory_id in train_trajectory_ids:
        entry = wind_conditions[trajectory_id]
        scales[trajectory_id] = float(entry["persistence_mse_median"])
        weights[trajectory_id] = float(entry["weight"])
        if not np.isfinite(scales[trajectory_id]) or scales[trajectory_id] <= 0:
            raise ValueError(f"invalid persistence scale for {trajectory_id}")
        if not np.isfinite(weights[trajectory_id]) or weights[trajectory_id] <= 0:
            raise ValueError(f"invalid loss weight for {trajectory_id}")
    weight_mean = float(np.mean(list(weights.values())))
    if not np.isclose(weight_mean, 1.0, rtol=1.0e-4, atol=1.0e-6):
        raise ValueError(f"wind loss weights mean {weight_mean} is not 1.0")
    record = {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "beta": float(payload["beta"]),
        "weight_mean": weight_mean,
        "train_wind_count": len(train_trajectory_ids),
        "wind_conditions": {
            tid: {
                "persistence_mse_median": scales[tid],
                "weight": weights[tid],
            }
            for tid in train_trajectory_ids
        },
    }
    return weights, scales, record


def main() -> None:
    args = parse_args()
    production_report = None
    if args.formal_config is not None:
        if args.allow_unhashed_data:
            raise ValueError("--allow-unhashed-data cannot be used with --formal-config")
        production_report = validate_production_contract(
            args.manifest,
            args.formal_config,
            verify_hashes=True,
            validate_values=True,
        )
        contract_l_ref = float(production_report["l_ref_m"])
        if args.l_ref is None:
            args.l_ref = contract_l_ref
        elif not np.isclose(args.l_ref, contract_l_ref):
            raise ValueError(
                f"--l-ref {args.l_ref} does not match manifest l_ref_m {contract_l_ref}"
            )
    validate_args(args)
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if production_report is not None:
        write_json_atomic(args.output_dir / "production_contract_audit.json", production_report)
    admission_audit = None
    if args.admission_audit is not None:
        admission_audit = load_admission_audit(args.admission_audit, args.manifest)
    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=not args.allow_unhashed_data,
        verify_hashes=not args.allow_unhashed_data and admission_audit is None,
    )
    shapes = [
        validate_trajectory_hdf5(
            record.hdf5_path, validate_values=admission_audit is None
        )
        for record in manifest.records
    ]
    state_dims = {shape.state_dim for shape in shapes}
    if len(state_dims) != 1:
        raise ValueError(f"all trajectories must use one state dimension, got {state_dims}")
    state_dim = state_dims.pop()

    normalizer_source = None
    if args.normalizer_path is None:
        normalizer = DynamicStateNormalizer.fit_from_manifest(
            manifest,
            u_ref_m_per_s=args.u_ref,
            l_ref_m=args.l_ref,
            p_farfield_kinematic=args.p_farfield_kinematic,
            subset_points=args.points,
            subset_seed=args.subset_seed,
        )
    else:
        normalizer = DynamicStateNormalizer.from_dict(
            json.loads(args.normalizer_path.read_text(encoding="utf-8"))
        )
        if normalizer.state_dim != state_dim:
            raise ValueError("frozen normalizer state dimension does not match dataset")
        if not np.isclose(normalizer.u_ref_m_per_s, args.u_ref):
            raise ValueError("frozen normalizer u_ref does not match --u-ref")
        if not np.isclose(normalizer.l_ref_m, args.l_ref):
            raise ValueError("frozen normalizer l_ref does not match --l-ref")
        if not np.isclose(normalizer.p_farfield_kinematic, args.p_farfield_kinematic):
            raise ValueError("frozen normalizer pressure reference does not match arguments")
        normalizer_source = {
            "path": str(args.normalizer_path.resolve()),
            "sha256": sha256_file(args.normalizer_path),
        }
    write_json_atomic(args.output_dir / "normalizer.json", normalizer.to_dict())
    datasets = {
        split: DynamicCFDOneStepDataset(
            manifest,
            split,
            normalizer,
            subset_points=args.points,
            subset_seed=args.subset_seed,
        )
        for split in ("train", "validation", "test")
    }
    validation_one_step_dataset = datasets["validation"]
    if 0 < args.validation_one_step_samples < len(validation_one_step_dataset):
        probe_indices = np.linspace(
            0, len(validation_one_step_dataset) - 1,
            args.validation_one_step_samples, dtype=np.int64,
        ).tolist()
        validation_one_step_dataset = Subset(validation_one_step_dataset, probe_indices)
    validation_loader = DataLoader(
        validation_one_step_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=args.pin_memory,
    )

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
            model, args.pretrained_checkpoint, expected_sha256=args.pretrained_sha256
        )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    run_manifest = {
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "formal_config": None
        if args.formal_config is None
        else str(args.formal_config.resolve()),
        "data_hashes_verified_in_this_run": not args.allow_unhashed_data and admission_audit is None,
        "source_hashes_verified_by_admission": admission_audit is not None,
        "data_admission_audit": admission_audit,
        "normalizer_source": normalizer_source,
        "wind_loss_scales": None,
        "model_name": args.model,
        "initialization": args.initialization,
        "seed": args.seed,
        "points": args.points,
        "state_dim": state_dim,
        "state_channels": ["Ux", "Uy", "Uz", "p"]
        if state_dim == 4
        else ["Ux", "Uy", "Uz", "p", "k", "omega"],
        "device": str(device),
        "model": vars(architecture),
        "checkpoint_load": load_manifest,
        "split_counts": {split: len(datasets[split].records) for split in datasets},
        "steps_per_epoch": args.steps_per_epoch or len(datasets["train"]),
        "early_stopping": {
            "min_epochs": args.min_epochs,
            "patience_epochs": args.early_stop_patience,
            "smoothing_validation_events": args.early_stop_smoothing,
            "minimum_relative_improvement": args.early_stop_min_relative_improvement,
            "validation_every_epochs": args.validation_every,
            "validation_one_step_samples": args.validation_one_step_samples or len(datasets["validation"]),
        },
    }
    wind_loss_weights: dict[str, float] | None = None
    wind_loss_scales: dict[str, float] | None = None
    if args.wind_loss_scales is not None:
        if normalizer_source is None:
            raise ValueError("--wind-loss-scales requires --normalizer-path")
        train_trajectory_ids = [
            record.trajectory_id
            for record in manifest.records_for_split("train", require_production_eligible=True)
        ]
        wind_loss_weights, wind_loss_scales, wind_scales_record = load_wind_loss_scales(
            args.wind_loss_scales,
            manifest_sha256=run_manifest["manifest_sha256"],
            normalizer_sha256=normalizer_source["sha256"],
            train_trajectory_ids=train_trajectory_ids,
        )
        run_manifest["wind_loss_scales"] = wind_scales_record
    write_json_atomic(args.output_dir / "run_manifest.json", run_manifest)

    history: list[dict] = []
    best_metric = float("inf")
    best_epoch = 0
    validation_values: list[float] = []
    cumulative_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        synchronize(device)
        started = time.perf_counter()
        sample_count = args.steps_per_epoch or len(datasets["train"])
        sampler = RandomSampler(
            datasets["train"],
            replacement=args.steps_per_epoch > 0,
            num_samples=sample_count,
            generator=torch.Generator().manual_seed(args.seed * 1_000_003 + epoch),
        )
        train_loader = DataLoader(
            datasets["train"],
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=0,
            pin_memory=args.pin_memory,
        )
        train_metrics = run_one_step_epoch(
            model, train_loader, device, optimizer, max_grad_norm=args.max_grad_norm,
            record_transition_metadata=True,
            wind_loss_weights=wind_loss_weights,
            wind_loss_scales=wind_loss_scales,
        )
        validation_checked = (
            (args.validate_first_epoch and epoch == 1)
            or epoch % args.validation_every == 0
        )
        validation_metrics = None
        validation_rollout = None
        smoothed_metric = None
        if validation_checked:
            validation_metrics = run_one_step_epoch(model, validation_loader, device)
            validation_rollout = rollout_split(
                model, datasets["validation"], device,
                max_steps=args.validation_rollout_steps,
            )
            validation_values.append(validation_rollout["relative_l2_mean"])
            smoothed_metric = float(np.mean(validation_values[-args.early_stop_smoothing:]))
        synchronize(device)
        epoch_seconds = time.perf_counter() - started
        cumulative_seconds += epoch_seconds
        transition_metadata = train_metrics["transitions"][0]
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_loss_raw": train_metrics["loss"],
            "train_loss_balanced": train_metrics.get("loss_balanced", train_metrics["loss"]),
            "train_persistence_loss": train_metrics["persistence_loss"],
            "train_loss_over_persistence": transition_metadata.get("loss_over_persistence"),
            "train_wind_loss_scale": transition_metadata.get("wind_loss_scale"),
            "train_wind_loss_weight": transition_metadata.get("wind_loss_weight"),
            "train_trajectory_id": transition_metadata["trajectory_id"],
            "train_time_index": transition_metadata["time_index"],
            "train_sample_index": transition_metadata["sample_index"],
            "validation_checked": validation_checked,
            "validation_loss": None if validation_metrics is None else validation_metrics["loss"],
            "validation_persistence_loss": None if validation_metrics is None else validation_metrics["persistence_loss"],
            "validation_rollout_relative_l2": None if validation_rollout is None else validation_rollout["relative_l2_mean"],
            "validation_rollout_relative_l2_smoothed": smoothed_metric,
            "epoch_seconds": epoch_seconds,
            "cumulative_seconds": cumulative_seconds,
            "peak_cuda_memory_allocated_mb": (
                None
                if device.type != "cuda"
                else float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
            ),
        }
        if not all(np.isfinite(value) for value in row.values() if isinstance(value, (int, float))):
            raise RuntimeError(f"non-finite training metric at epoch {epoch}: {row}")
        history.append(row)
        write_json_atomic(args.output_dir / "history.json", history)
        write_history_csv(args.output_dir / "epoch_history.csv", history)
        print(json.dumps(row, sort_keys=True), flush=True)

        if validation_checked:
            threshold = best_metric * (1.0 - args.early_stop_min_relative_improvement)
            if smoothed_metric < threshold:
                best_metric = smoothed_metric
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "normalizer": normalizer.to_dict(),
                        "run_manifest": run_manifest,
                        "epoch": epoch,
                        "validation_rollout_relative_l2": validation_rollout["relative_l2_mean"],
                        "validation_rollout_relative_l2_smoothed": smoothed_metric,
                    },
                    args.output_dir / "checkpoint_best.pt",
                )
        if epoch >= args.min_epochs and epoch - best_epoch >= args.early_stop_patience:
            break

    checkpoint = torch.load(
        args.output_dir / "checkpoint_best.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    if args.skip_final_evaluation:
        summary = {
            "status": "training_completed_pending_final_evaluation",
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_validation_rollout_relative_l2": best_metric,
        }
        write_json_atomic(args.output_dir / "summary.json", summary)
        for dataset in datasets.values():
            dataset.close()
        print(json.dumps(summary, indent=2), flush=True)
        return
    test_loader = DataLoader(
        datasets["test"], batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    test_one_step = run_one_step_epoch(model, test_loader, device)
    test_rollout = rollout_split(model, datasets["test"], device, max_steps=None)
    persistence_rollout = rollout_split(
        PersistenceModel().to(device), datasets["test"], device, max_steps=None
    )
    summary = {
        "status": "completed",
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_rollout_relative_l2": best_metric,
        "test_one_step": test_one_step,
        "test_full_cycle_rollout": test_rollout,
        "persistence_full_cycle_rollout": persistence_rollout,
    }
    write_json_atomic(args.output_dir / "summary.json", summary)
    for dataset in datasets.values():
        dataset.close()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
