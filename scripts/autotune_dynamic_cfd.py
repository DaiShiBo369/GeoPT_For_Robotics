"""Optuna hyperparameter search for the diagnostic H1 dynamic CFD sequence.

This is deliberately separate from the all-frame overfit script.  It uses a
time-block split so that tuning does not select parameters on future frames.
The model architecture and data normalization remain fixed; only optimizer
parameters are searched.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dynamic_cfd.diagnostic_overfit import fit_diagnostic_normalizer, load_diagnostic_sequence
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2
from models.DynamicTransolver import Model, load_geopt_backbone

DEFAULT_CKPT = Path("/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt")
DEFAULT_CKPT_SHA = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


def time_block_split(frames: int = 200) -> dict[str, list[int]]:
    """Return transition indices with a five-frame buffer around validation/test."""
    if frames < 20:
        raise ValueError("at least 20 frames are required")
    transitions = frames - 1
    train_end = min(140, transitions - 15)
    val_start = train_end + 5
    val_end = min(val_start + 25, transitions - 5)
    test_start = val_end + 5
    result = {
        "train": list(range(0, train_end)),
        "validation": list(range(val_start, val_end)),
        "test": list(range(test_start, transitions)),
        "buffers": list(range(train_end, val_start)) + list(range(val_end, test_start)),
    }
    if not result["train"] or not result["validation"] or not result["test"]:
        raise ValueError(f"invalid split for {frames} frames: {result}")
    return result


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_args(state_dim: int) -> SimpleNamespace:
    return SimpleNamespace(
        fun_dim=11, space_dim=3, state_dim=state_dim, boundary_dim=8,
        n_hidden=256, n_heads=8, n_layers=8, mlp_ratio=2, out_dim=state_dim,
        slice_num=32, dropout=0.0, act="gelu", geotype="unstructured",
        shapelist=None, checkpoint=False, unified_pos=False,
    )


def evaluate(model: torch.nn.Module, data: dict, indices: list[int], device: torch.device) -> float:
    model.eval()
    values: list[float] = []
    with torch.no_grad():
        for i in indices:
            previous = data["state"][i].unsqueeze(0).to(device)
            target = data["state"][i + 1].unsqueeze(0).to(device)
            prediction = model(data["query_xyz"].unsqueeze(0).to(device),
                               data["static_fx"][i + 1].unsqueeze(0).to(device),
                               previous, data["boundary_feat"][i].unsqueeze(0).to(device))
            mask = data["active_mask"][i + 1].unsqueeze(0).to(device)
            weight = data["loss_weight"].unsqueeze(0).to(device)
            values.append(float(weighted_relative_l2(prediction, target, mask, weight).mean()))
    return float(np.mean(values))


def train_trial(model: torch.nn.Module, data: dict, split: dict[str, list[int]], args,
                trial, output: Path, lr: float, weight_decay: float, max_grad_norm: float,
                warmup_epochs: int, device: torch.device) -> tuple[float, list[dict]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict] = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        if warmup_epochs > 0:
            scale = min(1.0, epoch / float(warmup_epochs))
            for group in optimizer.param_groups:
                group["lr"] = lr * scale
        started = time.perf_counter()
        model.train()
        order = list(split["train"])
        random.Random(args.seed + trial.number * 1009 + epoch).shuffle(order)
        losses = []
        for i in order:
            previous = data["state"][i].unsqueeze(0).to(device)
            target = data["state"][i + 1].unsqueeze(0).to(device)
            prediction = model(data["query_xyz"].unsqueeze(0).to(device),
                               data["static_fx"][i + 1].unsqueeze(0).to(device),
                               previous, data["boundary_feat"][i].unsqueeze(0).to(device))
            mask = data["active_mask"][i + 1].unsqueeze(0).to(device)
            weight = data["loss_weight"].unsqueeze(0).to(device)
            loss = weighted_masked_mse(prediction, target, mask, weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
        val = evaluate(model, data, split["validation"], device)
        best = min(best, val)
        row = {"trial": trial.number, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": float(np.mean(losses)),
               "validation_relative_l2": val, "seconds": time.perf_counter() - started}
        history.append(row)
        append_csv(output / "epoch_history.csv", [row])
        trial.report(val, epoch)
        atomic_json(output / "history.json", history)
        if trial.should_prune():
            raise _TrialPruned()
    return best, history


class _TrialPruned(Exception):
    pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna tuning for DynamicTransolver on H1 time blocks")
    p.add_argument("--hdf5", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--n-trials", type=int, default=16)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--points", type=int, default=8192)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--initialization", choices=("geopt_pretrained", "from_scratch"), default="geopt_pretrained")
    p.add_argument("--pretrained-checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--pretrained-sha256", default=DEFAULT_CKPT_SHA)
    p.add_argument("--storage", type=str, default=None, help="Optuna storage URL; sqlite path is also accepted")
    p.add_argument("--study-name", default="h1_dynamic_transolver_v0")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import optuna
    except ImportError as exc:
        raise SystemExit("Optuna is required for autotune; install it with `pip install optuna`." ) from exc
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; rerun with --device cpu or wait for a healthy driver.")
    if args.n_trials <= 0 or args.epochs <= 0 or args.points <= 0:
        raise ValueError("n-trials, epochs and points must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    with __import__("h5py").File(args.hdf5, "r") as handle:
        u_ref = float(handle.attrs["u_ref_m_per_s"]); l_ref = float(handle.attrs["l_ref_m"])
        frames = int(handle["state_raw"].shape[0])
    split = time_block_split(frames)
    normalizer = fit_diagnostic_normalizer(str(args.hdf5), u_ref_m_per_s=u_ref, l_ref_m=l_ref)
    sequence = load_diagnostic_sequence(str(args.hdf5), normalizer, point_count=args.points)
    data = {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in sequence.items()
            if key in ("query_xyz", "static_fx", "boundary_feat", "state", "active_mask", "loss_weight")}
    atomic_json(args.output_dir / "autotune_manifest.json", {
        "hdf5": str(args.hdf5.resolve()), "hdf5_sha256": sha256_file(args.hdf5), "frames": frames,
        "points": args.points, "split": split, "initialization": args.initialization,
        "architecture": vars(model_args(int(sequence["state"].shape[-1]))), "seed": args.seed,
    })
    device = torch.device(args.device)

    def objective(trial):
        trial_dir = args.output_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        lr = trial.suggest_float("lr", 2e-5, 5e-4, log=True)
        wd = trial.suggest_float("weight_decay", 1e-8, 1e-4, log=True)
        grad = trial.suggest_float("max_grad_norm", 0.25, 2.0)
        warmup = trial.suggest_int("warmup_epochs", 0, 5)
        model = Model(model_args(int(sequence["state"].shape[-1])))
        if args.initialization == "geopt_pretrained":
            load_geopt_backbone(model, args.pretrained_checkpoint, expected_sha256=args.pretrained_sha256)
        model.to(device)
        try:
            best, history = train_trial(model, data, split, args, trial, trial_dir, lr, wd, grad, warmup, device)
        except _TrialPruned:
            atomic_json(trial_dir / "trial.json", {"number": trial.number, "state": "pruned", "params": trial.params})
            raise optuna.TrialPruned()
        test = evaluate(model, data, split["test"], device)
        payload = {"number": trial.number, "state": "complete", "params": trial.params,
                   "best_validation_relative_l2": best, "test_relative_l2_at_end": test,
                   "epochs": len(history)}
        atomic_json(trial_dir / "trial.json", payload)
        return best

    storage = args.storage
    if storage and not "://" in storage:
        storage = "sqlite:///" + str(Path(storage).resolve())
    study = optuna.create_study(direction="minimize", study_name=args.study_name, storage=storage,
                                load_if_exists=True, pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=3),
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.n_trials)
    trials = [{"number": t.number, "state": t.state.name, "value": t.value, **t.params} for t in study.trials]
    append_csv(args.output_dir / "trials.csv", trials)
    atomic_json(args.output_dir / "study_summary.json", {
        "study_name": study.study_name, "best_trial": study.best_trial.number,
        "best_value": study.best_value, "best_params": study.best_params,
        "trials": trials,
    })
    print(json.dumps({"best_value": study.best_value, "best_params": study.best_params}, indent=2), flush=True)


if __name__ == "__main__":
    main()
