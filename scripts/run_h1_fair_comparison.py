#!/usr/bin/env python3
"""Fair single-trajectory time-extrapolation comparison for H1 dynamic CFD."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.dynamic_cfd import DynamicStateNormalizer, nested_point_indices
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2
from models.DynamicTransolver import Model as DynamicTransolver
from models.DynamicTransolver import load_geopt_backbone, load_geopt_backbone_truncated


GEOPT_CHECKPOINT = Path("/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt")
GEOPT_SHA256 = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"
MODEL_NAMES = ("dynamic_scratch", "dynamic_geopt", "mgn_knn", "sdf_gns")


def time_block_split(frames: int) -> dict[str, list[int]]:
    if frames != 200:
        raise ValueError(f"fair-v1 requires exactly 200 frames, got {frames}")
    return {
        "train": list(range(0, 140)),
        "buffer": list(range(140, 145)) + list(range(170, 175)),
        "validation": list(range(145, 170)),
        "test": list(range(175, 199)),
    }


def training_frame_count_split(frames: int, train_frames: int) -> dict[str, list[int]]:
    """Keep validation/test fixed while varying the contiguous training prefix."""
    if frames != 200:
        raise ValueError(f"frame-count protocol requires exactly 200 frames, got {frames}")
    if train_frames < 2 or train_frames > 150:
        raise ValueError(f"train-frames must be in [2, 150], got {train_frames}")
    return {
        "train": list(range(0, train_frames - 1)),
        "buffer": list(range(train_frames - 1, 150)) + list(range(170, 175)),
        "validation": list(range(150, 170)),
        "test": list(range(175, 199)),
    }


def model_args(
    hidden: int = 256,
    layers: int = 8,
    heads: int = 8,
    slices: int = 32,
) -> Namespace:
    return Namespace(
        fun_dim=11, space_dim=3, state_dim=4, boundary_dim=8,
        n_hidden=hidden, n_heads=heads, n_layers=layers, mlp_ratio=2, out_dim=4,
        slice_num=slices, dropout=0.0, act="gelu", geotype="unstructured",
        shapelist=None, checkpoint=False, unified_pos=False,
    )


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_history(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def load_data(
    path: Path,
    points: int,
    device: torch.device,
    train_frames: int | None = None,
) -> tuple[dict, DynamicStateNormalizer]:
    with h5py.File(path, "r") as source:
        frames, total_points, channels = source["state_raw"].shape
        if channels != 4:
            raise ValueError("fair-v1 requires [Ux,Uy,Uz,p] state")
        indices = np.sort(nested_point_indices(
            total_points, points, seed=20260806, point_bank_id="h1_fair_v1"
        ))
        raw = np.asarray(source["state_raw"][:, indices], dtype=np.float32)
        valid = np.asarray(source["valid_mask"][:, indices], dtype=bool)
        fluid = np.asarray(source["fluid_mask"][:, indices], dtype=bool)
        active = valid & fluid
        query = np.asarray(source["query_xyz_normalized"][indices], dtype=np.float32)
        static_fx = np.asarray(source["static_fx"][:, indices], dtype=np.float32)
        boundary = np.asarray(source["boundary_feat"][:, indices], dtype=np.float32)
        loss_weight = np.asarray(source["loss_weight"][indices], dtype=np.float32)
        u_ref = float(source.attrs["u_ref_m_per_s"])
        l_ref = float(source.attrs["l_ref_m"])

    split = (
        time_block_split(frames)
        if train_frames is None
        else training_frame_count_split(frames, train_frames)
    )
    train_state_frames = np.arange(0, max(split["train"]) + 2)
    probe = DynamicStateNormalizer(
        u_ref_m_per_s=u_ref, l_ref_m=l_ref, p_farfield_kinematic=0.0,
        mean=np.zeros(4), std=np.ones(4),
    )
    train_values = probe._nondimensionalize(raw[train_state_frames][active[train_state_frames]])
    normalizer = DynamicStateNormalizer(
        u_ref_m_per_s=u_ref, l_ref_m=l_ref, p_farfield_kinematic=0.0,
        mean=train_values.mean(axis=0), std=np.maximum(train_values.std(axis=0), 1.0e-6),
    )
    state = np.zeros_like(raw)
    state[active] = normalizer.encode(raw[active])
    arrays = {
        "indices": indices,
        "split": split,
        "query": torch.from_numpy(query).unsqueeze(0).to(device),
        "static_fx": torch.from_numpy(static_fx).to(device),
        "boundary": torch.from_numpy(boundary).to(device),
        "state": torch.from_numpy(state).to(device),
        "active": torch.from_numpy(active).to(device),
        "loss_weight": torch.from_numpy(loss_weight).unsqueeze(0).to(device),
    }
    return arrays, normalizer


def build_model(
    name: str,
    data: dict,
    device: torch.device,
    *,
    hidden: int = 256,
    layers: int = 8,
    heads: int = 8,
    slices: int = 32,
    geopt_init_mode: str = "strict",
) -> tuple[torch.nn.Module, dict | None]:
    if name in ("dynamic_scratch", "dynamic_geopt"):
        model = DynamicTransolver(model_args(hidden, layers, heads, slices))
        preload = None
        if name == "dynamic_geopt":
            if geopt_init_mode == "truncated":
                preload = load_geopt_backbone_truncated(
                    model, GEOPT_CHECKPOINT, expected_sha256=GEOPT_SHA256
                )
            elif geopt_init_mode == "strict":
                preload = load_geopt_backbone(
                    model, GEOPT_CHECKPOINT, expected_sha256=GEOPT_SHA256
                )
            else:
                raise ValueError(f"unknown geopt init mode: {geopt_init_mode!r}")
    else:
        model = build_graph_model(
            data["query"][0].cpu().numpy(), model=name,
            k=16, hidden=96, processors=3, history=1,
        )
        preload = None
    return model.to(device), preload


def transition(model: torch.nn.Module, data: dict, index: int, previous: torch.Tensor | None = None):
    previous = data["state"][index:index + 1] if previous is None else previous
    target = data["state"][index + 1:index + 2]
    mask = data["active"][index + 1:index + 2]
    prediction = model(
        data["query"], data["static_fx"][index + 1:index + 2],
        previous, data["boundary"][index:index + 1],
    )
    mse = weighted_masked_mse(prediction, target, mask, data["loss_weight"])
    relative = weighted_relative_l2(prediction, target, mask, data["loss_weight"]).mean()
    return prediction, mse, relative


def evaluate_one_step(model: torch.nn.Module, data: dict, indices: list[int]) -> dict:
    model.eval()
    losses, relatives, persistence = [], [], []
    with torch.inference_mode():
        for index in indices:
            _, mse, relative = transition(model, data, index)
            target = data["state"][index + 1:index + 2]
            mask = data["active"][index + 1:index + 2]
            baseline = weighted_relative_l2(
                data["state"][index:index + 1], target, mask, data["loss_weight"]
            ).mean()
            losses.append(float(mse)); relatives.append(float(relative)); persistence.append(float(baseline))
    return {
        "mse_mean": float(np.mean(losses)),
        "relative_l2_mean": float(np.mean(relatives)),
        "relative_l2_p95": float(np.percentile(relatives, 95)),
        "relative_l2_max": float(np.max(relatives)),
        "persistence_relative_l2_mean": float(np.mean(persistence)),
    }


def evaluate_rollout(model: torch.nn.Module, data: dict, indices: list[int], device: torch.device) -> dict:
    model.eval()
    current = data["state"][indices[0]:indices[0] + 1]
    relatives, losses, latency = [], [], []
    with torch.inference_mode():
        for index in indices:
            current = current * data["active"][index].view(1, -1, 1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            current, mse, relative = transition(model, data, index, previous=current)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency.append((time.perf_counter() - started) * 1000.0)
            losses.append(float(mse)); relatives.append(float(relative))
    horizons = sorted(set((1, 5, 10, 15, 20, len(indices))))
    return {
        "mse_mean": float(np.mean(losses)),
        "relative_l2_mean": float(np.mean(relatives)),
        "relative_l2_p95": float(np.percentile(relatives, 95)),
        "relative_l2_final": float(relatives[-1]),
        "relative_l2_max": float(np.max(relatives)),
        "relative_l2_at_horizon": {str(h): relatives[h - 1] for h in horizons},
        "inference_ms_mean": float(np.mean(latency)),
        "inference_ms_p95": float(np.percentile(latency, 95)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument(
        "--geopt-init-mode",
        choices=("strict", "truncated"),
        default="strict",
        help=(
            "strict requires the 256/8/32 GeoPT shapes to match; "
            "truncated keeps the first target_size channels/heads/slices."
        ),
    )
    parser.add_argument("--train-frames", type=int)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.min_epochs <= 0 or args.patience <= 0 or args.points <= 0:
        raise ValueError("epochs, min-epochs, patience and points must be positive")
    if args.min_epochs > args.epochs:
        raise ValueError("min-epochs must not exceed epochs")
    if args.hidden_dim <= 0 or args.layers <= 0 or args.heads <= 0 or args.slices <= 0:
        raise ValueError("hidden-dim, layers, heads and slices must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    data, normalizer = load_data(args.hdf5, args.points, device, args.train_frames)
    model, preload = build_model(
        args.model,
        data,
        device,
        hidden=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        slices=args.slices,
        geopt_init_mode=args.geopt_init_mode,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best_value, best_epoch, stale = [], float("inf"), 0, 0
    generator = np.random.default_rng(args.seed)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for index in generator.permutation(data["split"]["train"]):
            _, loss, _ = transition(model, data, int(index))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate_one_step(model, data, data["split"]["validation"])
        row = {
            "epoch": epoch, "updates": epoch * len(data["split"]["train"]),
            "train_mse": float(np.mean(losses)),
            "validation_relative_l2": validation["relative_l2_mean"],
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row); write_history(args.output / "epoch_history.csv", history)
        print(json.dumps(row), flush=True)
        if validation["relative_l2_mean"] < best_value:
            best_value, best_epoch, stale = validation["relative_l2_mean"], epoch, 0
            torch.save({
                "model": model.state_dict(), "model_name": args.model,
                "normalizer": normalizer.to_dict(), "indices": data["indices"].tolist(),
                "epoch": epoch, "validation": validation, "preload": preload,
            }, args.output / "best.pt")
        else:
            stale += 1
        if epoch >= args.min_epochs and stale >= args.patience:
            break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    test_one_step = evaluate_one_step(model, data, data["split"]["test"])
    test_rollout = evaluate_rollout(model, data, data["split"]["test"], device)
    summary = {
        "protocol": (
            "h1_single_trajectory_training_frame_scaling_v1"
            if args.train_frames is not None
            else "h1_single_trajectory_time_extrapolation_fair_v1"
        ),
        "diagnostic_only": True,
        "model": args.model, "seed": args.seed, "points": args.points,
        "train_frames": args.train_frames,
        "architecture": {
            "hidden_dim": args.hidden_dim,
            "layers": args.layers,
            "heads": args.heads,
            "slices": args.slices,
        },
        "geopt_init_mode": (
            args.geopt_init_mode if args.model == "dynamic_geopt" else None
        ),
        "epochs_completed": len(history), "best_epoch": best_epoch,
        "early_stopping": {"minimum_epochs": args.min_epochs, "patience": args.patience},
        "best_validation_relative_l2": best_value,
        "split": data["split"], "train_loss": "weighted_masked_mse",
        "lr": args.lr, "weight_decay": args.weight_decay,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "preload": preload, "test_one_step": test_one_step,
        "test_rollout": test_rollout,
        "peak_evaluation_memory_mib": (
            float(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
