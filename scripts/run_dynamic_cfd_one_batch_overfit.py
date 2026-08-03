from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import resource
import sys
import time
from argparse import Namespace
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dynamic_cfd.diagnostic_overfit import (
    fit_diagnostic_normalizer,
    load_diagnostic_transition,
)
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2
from models.DynamicTransolver import Model, load_geopt_backbone


DEFAULT_CHECKPOINT = Path("/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt")
DEFAULT_CHECKPOINT_SHA256 = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overfit one real diagnostic CFD transition with DynamicTransolver V0"
    )
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--transition-index", type=int, default=-1)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--subset-seed", type=int, default=20260803)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--min-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--target-relative-l2", type=float, default=1.0e-2)
    parser.add_argument("--required-loss-reduction", type=float, default=100.0)
    parser.add_argument("--inference-warmup", type=int, default=20)
    parser.add_argument("--inference-repeats", type=int, default=100)
    parser.add_argument(
        "--initialization", choices=("geopt_pretrained", "from_scratch"), default="geopt_pretrained"
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--checkpoint-sha256", default=DEFAULT_CHECKPOINT_SHA256)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--mlp-ratio", type=int, default=2)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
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


def model_args(args: argparse.Namespace, state_dim: int) -> Namespace:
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
        checkpoint=False,
        unified_pos=False,
    )


def plot_history(path: Path, history: list[dict], persistence_loss: float) -> None:
    steps = [row["step"] for row in history]
    losses = [row["loss"] for row in history]
    relative = [row["relative_l2"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    axes[0].plot(steps, losses, color="#2459c4", linewidth=1.8, label="DynamicTransolver")
    axes[0].axhline(
        persistence_loss, color="#9a6500", linestyle="--", linewidth=1.3, label="Persistence"
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Optimization step")
    axes[0].set_ylabel("Weighted normalized MSE")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)
    axes[1].plot(steps, relative, color="#087f68", linewidth=1.8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Optimization step")
    axes[1].set_ylabel("Weighted relative L2")
    axes[1].grid(alpha=0.22)
    fig.suptitle("One-batch overfit on a real legacy CFD transition", fontsize=12)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_mib(value: int) -> float:
    return float(value) / (1024.0**2)


def benchmark_inference(
    model: torch.nn.Module,
    batch: dict,
    device: torch.device,
    *,
    warmup: int,
    repeats: int,
) -> dict:
    model.eval()
    inputs = (
        batch["query_xyz"],
        batch["static_fx"],
        batch["previous_state"],
        batch["boundary_feat"],
    )
    with torch.inference_mode():
        for _ in range(warmup):
            prediction = model(*inputs)
        synchronize(device)

        if device.type == "cuda":
            baseline_allocated = torch.cuda.memory_allocated(device)
            baseline_reserved = torch.cuda.memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            pairs = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(repeats)
            ]
            for start, end in pairs:
                start.record()
                prediction = model(*inputs)
                end.record()
            torch.cuda.synchronize(device)
            milliseconds = np.asarray(
                [start.elapsed_time(end) for start, end in pairs], dtype=np.float64
            )
            memory = {
                "baseline_allocated_mib": memory_mib(baseline_allocated),
                "baseline_reserved_mib": memory_mib(baseline_reserved),
                "peak_allocated_mib": memory_mib(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_mib": memory_mib(torch.cuda.max_memory_reserved(device)),
                "incremental_peak_allocated_mib": memory_mib(
                    max(torch.cuda.max_memory_allocated(device) - baseline_allocated, 0)
                ),
            }
            properties = torch.cuda.get_device_properties(device)
            device_info = {
                "name": properties.name,
                "total_memory_mib": memory_mib(properties.total_memory),
                "cuda_version": torch.version.cuda,
            }
        else:
            samples = []
            for _ in range(repeats):
                started = time.perf_counter()
                prediction = model(*inputs)
                samples.append((time.perf_counter() - started) * 1000.0)
            milliseconds = np.asarray(samples, dtype=np.float64)
            memory = {"process_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0}
            device_info = {"name": "cpu"}

    return {
        "scope": "model_forward_only_excludes_hdf5_and_host_to_device_transfer",
        "warmup_iterations": warmup,
        "measured_iterations": repeats,
        "batch_size": int(batch["query_xyz"].shape[0]),
        "points": int(batch["query_xyz"].shape[1]),
        "state_channels": int(prediction.shape[-1]),
        "output_shape": list(prediction.shape),
        "latency_ms": {
            "mean": float(milliseconds.mean()),
            "median": float(np.median(milliseconds)),
            "p95": float(np.percentile(milliseconds, 95)),
            "min": float(milliseconds.min()),
            "max": float(milliseconds.max()),
            "std": float(milliseconds.std()),
        },
        "throughput_frames_per_second_from_mean": float(1000.0 / milliseconds.mean()),
        "memory": memory,
        "device": device_info,
    }


def main() -> None:
    args = parse_args()
    args.hdf5 = args.hdf5.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.steps <= 0 or args.min_steps <= 0 or args.min_steps > args.steps:
        raise ValueError("steps/min-steps are invalid")
    if args.points <= 0 or args.lr <= 0 or args.target_relative_l2 <= 0:
        raise ValueError("points, lr, and target-relative-l2 must be positive")
    if args.inference_warmup < 0 or args.inference_repeats <= 0:
        raise ValueError("inference-warmup must be non-negative and inference-repeats positive")
    if args.required_loss_reduction <= 1:
        raise ValueError("required-loss-reduction must exceed one")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.hdf5, "r") as handle:
        u_ref = float(handle.attrs["u_ref_m_per_s"])
        l_ref = float(handle.attrs["l_ref_m"])
    normalizer = fit_diagnostic_normalizer(
        str(args.hdf5), u_ref_m_per_s=u_ref, l_ref_m=l_ref
    )
    batch = load_diagnostic_transition(
        str(args.hdf5),
        args.transition_index,
        normalizer,
        point_count=args.points,
        subset_seed=args.subset_seed,
    )
    state_dim = int(batch["target_state"].shape[-1])
    device = torch.device(args.device)
    tensor_keys = (
        "query_xyz",
        "static_fx",
        "previous_state",
        "boundary_feat",
        "target_state",
        "previous_mask",
        "loss_mask",
        "loss_weight",
    )
    for key in tensor_keys:
        batch[key] = batch[key].to(device)

    architecture = model_args(args, state_dim)
    model = Model(architecture)
    checkpoint_load = None
    if args.initialization == "geopt_pretrained":
        checkpoint_load = load_geopt_backbone(
            model, args.checkpoint, expected_sha256=args.checkpoint_sha256
        )
    model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    with torch.no_grad():
        initial_prediction = model(
            batch["query_xyz"],
            batch["static_fx"],
            batch["previous_state"],
            batch["boundary_feat"],
        )
        persistence_loss = float(
            weighted_masked_mse(
                batch["previous_state"],
                batch["target_state"],
                batch["loss_mask"],
                batch["loss_weight"],
            )
        )
        initial_delta_max = float(
            torch.max(torch.abs(initial_prediction - batch["previous_state"]))
        )
    if initial_delta_max != 0.0:
        raise RuntimeError(f"zero-initialized model is not exact persistence: {initial_delta_max}")

    run_manifest = {
        "diagnostic_only": True,
        "training_data_eligible": False,
        "claim_boundary": "software/data integration and memorization only",
        "hdf5": str(args.hdf5),
        "hdf5_sha256": sha256_file(args.hdf5),
        "time_current": batch["time_current"],
        "time_next": batch["time_next"],
        "points": args.points,
        "state_dim": state_dim,
        "initialization": args.initialization,
        "checkpoint_load": checkpoint_load,
        "model": vars(architecture),
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_grad_norm": args.max_grad_norm,
        },
        "normalizer": normalizer.to_dict(),
        "persistence_loss": persistence_loss,
        "initial_persistence_max_abs_error": initial_delta_max,
    }
    write_json(args.output_dir / "run_manifest.json", run_manifest)

    history: list[dict] = []
    started = time.perf_counter()
    final_prediction = initial_prediction
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, args.steps + 1):
        synchronize(device)
        step_started = time.perf_counter()
        model.train()
        prediction = model(
            batch["query_xyz"],
            batch["static_fx"],
            batch["previous_state"],
            batch["boundary_feat"],
        )
        loss = weighted_masked_mse(
            prediction,
            batch["target_state"],
            batch["loss_mask"],
            batch["loss_weight"],
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            final_prediction = model(
                batch["query_xyz"],
                batch["static_fx"],
                batch["previous_state"],
                batch["boundary_feat"],
            )
            evaluated_loss = weighted_masked_mse(
                final_prediction,
                batch["target_state"],
                batch["loss_mask"],
                batch["loss_weight"],
            )
            relative_l2 = weighted_relative_l2(
                final_prediction,
                batch["target_state"],
                batch["loss_mask"],
                batch["loss_weight"],
            ).mean()
        synchronize(device)
        row = {
            "step": step,
            "loss": float(evaluated_loss),
            "relative_l2": float(relative_l2),
            "loss_reduction": persistence_loss / max(float(evaluated_loss), 1.0e-30),
            "grad_norm": float(grad_norm),
            "step_seconds": time.perf_counter() - step_started,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if device.type == "cuda":
            row["peak_training_allocated_mib"] = memory_mib(
                torch.cuda.max_memory_allocated(device)
            )
            row["peak_training_reserved_mib"] = memory_mib(
                torch.cuda.max_memory_reserved(device)
            )
        if not all(np.isfinite(value) for value in row.values()):
            raise RuntimeError(f"non-finite metric at step {step}: {row}")
        history.append(row)
        if step == 1 or step % 10 == 0:
            write_history(args.output_dir / "history.csv", history)
            write_json(args.output_dir / "history.json", history)
            print(json.dumps(row, sort_keys=True), flush=True)
        if (
            step >= args.min_steps
            and row["relative_l2"] <= args.target_relative_l2
            and row["loss_reduction"] >= args.required_loss_reduction
        ):
            break

    write_history(args.output_dir / "history.csv", history)
    write_json(args.output_dir / "history.json", history)
    plot_history(args.output_dir / "overfit_convergence.png", history, persistence_loss)

    active = batch["loss_mask"][0].cpu().numpy().astype(bool)
    predicted_normalized = final_prediction[0].detach().cpu().numpy()
    target_normalized = batch["target_state"][0].cpu().numpy()
    predicted_raw = normalizer.decode(predicted_normalized[active])
    target_raw = normalizer.decode(target_normalized[active])
    physical_rmse = np.sqrt(np.mean(np.square(predicted_raw - target_raw), axis=0))
    training_performance = {
        "total_seconds": history[-1]["elapsed_seconds"],
        "mean_step_seconds": float(np.mean([row["step_seconds"] for row in history])),
        "median_step_seconds": float(np.median([row["step_seconds"] for row in history])),
        "process_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    if device.type == "cuda":
        training_performance.update(
            {
                "peak_allocated_mib": memory_mib(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_mib": memory_mib(torch.cuda.max_memory_reserved(device)),
            }
        )
    inference_performance = benchmark_inference(
        model,
        batch,
        device,
        warmup=args.inference_warmup,
        repeats=args.inference_repeats,
    )
    final = history[-1]
    passed = (
        final["relative_l2"] <= args.target_relative_l2
        and final["loss_reduction"] >= args.required_loss_reduction
    )
    summary = {
        "status": "passed" if passed else "threshold_not_reached",
        "diagnostic_only": True,
        "training_data_eligible": False,
        "steps_completed": len(history),
        "time_current": batch["time_current"],
        "time_next": batch["time_next"],
        "supervised_points": int(active.sum()),
        "persistence_loss": persistence_loss,
        "final_loss": final["loss"],
        "final_relative_l2": final["relative_l2"],
        "loss_reduction": final["loss_reduction"],
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "training_performance": training_performance,
        "single_frame_inference": inference_performance,
        "physical_rmse": {
            name: float(value)
            for name, value in zip(("Ux_m_per_s", "Uy_m_per_s", "Uz_m_per_s", "p_m2_per_s2"), physical_rmse)
        },
        "thresholds": {
            "target_relative_l2": args.target_relative_l2,
            "required_loss_reduction": args.required_loss_reduction,
        },
        "interpretation": (
            "A pass verifies that the V0 implementation can memorize one observed CFD transition. "
            "It does not establish rollout stability, generalization, or CFD fidelity."
        ),
    }
    torch.save(
        {
            "model": model.state_dict(),
            "normalizer": normalizer.to_dict(),
            "summary": summary,
        },
        args.output_dir / "checkpoint_final.pt",
    )
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
