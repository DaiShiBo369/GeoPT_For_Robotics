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
from torch.utils.data import DataLoader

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
        "--initialization", choices=("geopt_pretrained", "from_scratch"), required=True
    )
    parser.add_argument("--pretrained-checkpoint", type=Path)
    parser.add_argument("--pretrained-sha256", default=DEFAULT_GEOPT_SHA256)
    parser.add_argument(
        "--allow-unhashed-data",
        action="store_true",
        help="diagnostic-only escape hatch; formal runs require and verify every HDF5 hash",
    )
    parser.add_argument("--points", type=int, default=70000)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--early-stop-patience", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1)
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
    if args.epochs <= 0 or args.early_stop_patience <= 0:
        raise ValueError("epochs and early-stop-patience must be positive")
    if args.points <= 0 or args.batch_size <= 0 or args.validation_rollout_steps <= 0:
        raise ValueError("points, batch-size, and validation-rollout-steps must be positive")
    if args.l_ref is None or args.l_ref <= 0 or args.u_ref <= 0:
        raise ValueError("l-ref and u-ref must be positive")
    if args.initialization == "geopt_pretrained" and args.pretrained_checkpoint is None:
        raise ValueError("--pretrained-checkpoint is required for geopt_pretrained")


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
    manifest = load_trajectory_manifest(
        args.manifest,
        require_production_eligible=True,
        require_hashes=not args.allow_unhashed_data,
        verify_hashes=not args.allow_unhashed_data,
    )
    shapes = [validate_trajectory_hdf5(record.hdf5_path) for record in manifest.records]
    state_dims = {shape.state_dim for shape in shapes}
    if len(state_dims) != 1:
        raise ValueError(f"all trajectories must use one state dimension, got {state_dims}")
    state_dim = state_dims.pop()

    normalizer = DynamicStateNormalizer.fit_from_manifest(
        manifest,
        u_ref_m_per_s=args.u_ref,
        l_ref_m=args.l_ref,
        p_farfield_kinematic=args.p_farfield_kinematic,
        subset_points=args.points,
        subset_seed=args.subset_seed,
    )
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
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=args.device == "cuda",
        generator=generator,
    )
    validation_loader = DataLoader(
        datasets["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=args.device == "cuda",
    )

    device = torch.device(args.device)
    architecture = make_model_args(args, state_dim)
    model = Model(architecture)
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
        "data_hashes_verified": not args.allow_unhashed_data,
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
    }
    write_json_atomic(args.output_dir / "run_manifest.json", run_manifest)

    history: list[dict] = []
    best_metric = float("inf")
    best_epoch = 0
    cumulative_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        synchronize(device)
        started = time.perf_counter()
        train_metrics = run_one_step_epoch(
            model, train_loader, device, optimizer, max_grad_norm=args.max_grad_norm
        )
        validation_metrics = run_one_step_epoch(model, validation_loader, device)
        validation_rollout = rollout_split(
            model,
            datasets["validation"],
            device,
            max_steps=args.validation_rollout_steps,
        )
        synchronize(device)
        epoch_seconds = time.perf_counter() - started
        cumulative_seconds += epoch_seconds
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_persistence_loss": train_metrics["persistence_loss"],
            "validation_loss": validation_metrics["loss"],
            "validation_persistence_loss": validation_metrics["persistence_loss"],
            "validation_rollout_relative_l2": validation_rollout["relative_l2_mean"],
            "epoch_seconds": epoch_seconds,
            "cumulative_seconds": cumulative_seconds,
        }
        if not all(np.isfinite(value) for value in row.values()):
            raise RuntimeError(f"non-finite training metric at epoch {epoch}: {row}")
        history.append(row)
        write_json_atomic(args.output_dir / "history.json", history)
        write_history_csv(args.output_dir / "epoch_history.csv", history)
        print(json.dumps(row, sort_keys=True), flush=True)

        selection_metric = validation_rollout["relative_l2_mean"]
        if selection_metric < best_metric:
            best_metric = selection_metric
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "normalizer": normalizer.to_dict(),
                    "run_manifest": run_manifest,
                    "epoch": epoch,
                    "validation_rollout_relative_l2": selection_metric,
                },
                args.output_dir / "checkpoint_best.pt",
            )
        if epoch - best_epoch >= args.early_stop_patience:
            break

    checkpoint = torch.load(
        args.output_dir / "checkpoint_best.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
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
