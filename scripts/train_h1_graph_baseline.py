#!/usr/bin/env python3
"""Train/smoke-test the adapted Eulerian MGN-kNN or SDF-GNS baseline.

This deliberately supports the diagnostic single-trajectory H1 file.  It is a
benchmark harness, not a claim that the legacy trajectory is production data.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.dynamic_cfd import DynamicStateNormalizer, nested_point_indices
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", type=Path, required=True)
    p.add_argument("--model", choices=("mgn_knn", "sdf_gns"), default="mgn_knn")
    p.add_argument("--points", type=int, default=4096)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--processors", type=int, default=3)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-transitions", type=int, default=None,
                   help="limit transitions for smoke tests; default uses all T-1")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    return p


def main() -> None:
    args = parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.hdf5, "r") as source:
        frames, total_points, channels = source["state_raw"].shape
        if channels != 4 or frames < 2:
            raise ValueError("baseline expects [T,N,4] with at least two frames")
        indices = np.sort(nested_point_indices(total_points, min(args.points, total_points), seed=0, point_bank_id="h1"))
        xyz = np.asarray(source["query_xyz_normalized"][indices], dtype=np.float32)
        # Fit only on the available diagnostic trajectory; report this explicitly.
        raw = np.asarray(source["state_raw"][:, indices], dtype=np.float32)
        valid = np.asarray(source["valid_mask"][:, indices], dtype=bool) & np.asarray(source["fluid_mask"][:, indices], dtype=bool)
        loss_weight = np.asarray(source["loss_weight"][indices], dtype=np.float32)
        u_ref = float(source.attrs.get("u_ref_m_per_s", 1.0))
        l_ref = float(source.attrs.get("l_ref_m", 1.0))
    probe = DynamicStateNormalizer(u_ref_m_per_s=u_ref, l_ref_m=l_ref,
                                   p_farfield_kinematic=0.0, mean=np.zeros(4), std=np.ones(4))
    transformed = probe._nondimensionalize(raw[valid])
    normalizer = DynamicStateNormalizer(u_ref_m_per_s=u_ref, l_ref_m=l_ref,
                                        p_farfield_kinematic=0.0, mean=transformed.mean(0),
                                        std=np.maximum(transformed.std(0), 1e-6))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    model = build_graph_model(xyz, model=args.model, k=min(args.k, len(xyz)-1), hidden=args.hidden, processors=args.processors).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    with h5py.File(args.hdf5, "r") as source:
        for epoch in range(1, args.epochs + 1):
            model.train()
            start = time.perf_counter()
            losses = []
            # One transition per optimizer update keeps memory bounded at 30k points.
            transition_count = frames - 1 if args.max_transitions is None else min(frames - 1, args.max_transitions)
            for frame in range(transition_count):
                prev_raw = np.asarray(source["state_raw"][frame, indices], dtype=np.float32)
                target_raw = np.asarray(source["state_raw"][frame + 1, indices], dtype=np.float32)
                prev_mask = np.asarray(source["valid_mask"][frame, indices], dtype=bool) & np.asarray(source["fluid_mask"][frame, indices], dtype=bool)
                target_mask = np.asarray(source["valid_mask"][frame + 1, indices], dtype=bool) & np.asarray(source["fluid_mask"][frame + 1, indices], dtype=bool)
                previous = np.zeros_like(prev_raw); target = np.zeros_like(target_raw)
                previous[prev_mask] = normalizer.encode(prev_raw[prev_mask]); target[target_mask] = normalizer.encode(target_raw[target_mask])
                static_fx = np.asarray(source["static_fx"][frame + 1, indices], dtype=np.float32)
                boundary = np.asarray(source["boundary_feat"][frame, indices], dtype=np.float32)
                mask = torch.from_numpy(target_mask).unsqueeze(0).to(device)
                weight = torch.from_numpy(loss_weight).unsqueeze(0).to(device)
                xyz_t = torch.from_numpy(xyz).unsqueeze(0).to(device)
                static_t = torch.from_numpy(static_fx).unsqueeze(0).to(device)
                prev_t = torch.from_numpy(previous).unsqueeze(0).to(device)
                boundary_t = torch.from_numpy(boundary).unsqueeze(0).to(device)
                target_t = torch.from_numpy(target).unsqueeze(0).to(device)
                pred = model(xyz_t, static_t, prev_t, boundary_t)
                loss = weighted_masked_mse(pred, target_t, mask, weight)
                optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                metric = float(np.mean(losses))
            history.append({"epoch": epoch, "loss": metric, "elapsed_s": time.perf_counter()-start})
            print(f"epoch={epoch} loss={metric:.6g}", flush=True)
    torch.save({"model": model.state_dict(), "normalizer": normalizer.to_dict(), "indices": indices.tolist(), "model_name": args.model}, args.output / "checkpoint.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "loss", "elapsed_s")); writer.writeheader(); writer.writerows(history)
    relative_l2 = []
    persistence_l2 = []
    inference_ms = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    with h5py.File(args.hdf5, "r") as source, torch.inference_mode():
        xyz_t = torch.from_numpy(xyz).unsqueeze(0).to(device)
        for frame in range(transition_count):
            prev_raw = np.asarray(source["state_raw"][frame, indices], dtype=np.float32)
            target_raw = np.asarray(source["state_raw"][frame + 1, indices], dtype=np.float32)
            prev_mask = np.asarray(source["valid_mask"][frame, indices], dtype=bool) & np.asarray(source["fluid_mask"][frame, indices], dtype=bool)
            target_mask = np.asarray(source["valid_mask"][frame + 1, indices], dtype=bool) & np.asarray(source["fluid_mask"][frame + 1, indices], dtype=bool)
            previous = np.zeros_like(prev_raw); target = np.zeros_like(target_raw)
            previous[prev_mask] = normalizer.encode(prev_raw[prev_mask]); target[target_mask] = normalizer.encode(target_raw[target_mask])
            previous_t = torch.from_numpy(previous).unsqueeze(0).to(device)
            target_t = torch.from_numpy(target).unsqueeze(0).to(device)
            static_t = torch.from_numpy(np.asarray(source["static_fx"][frame + 1, indices], dtype=np.float32)).unsqueeze(0).to(device)
            boundary_t = torch.from_numpy(np.asarray(source["boundary_feat"][frame, indices], dtype=np.float32)).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(target_mask).unsqueeze(0).to(device)
            weight_t = torch.from_numpy(loss_weight).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            prediction = model(xyz_t, static_t, previous_t, boundary_t)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_ms.append((time.perf_counter() - started) * 1000.0)
            relative_l2.append(float(weighted_relative_l2(prediction, target_t, mask_t, weight_t).mean()))
            persistence_l2.append(float(weighted_relative_l2(previous_t, target_t, mask_t, weight_t).mean()))
    peak_memory_mib = float(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None
    summary = {
        "model": args.model,
        "points": len(indices),
        "epochs": args.epochs,
        "transitions": transition_count,
        "one_step_relative_l2_mean": float(np.mean(relative_l2)),
        "persistence_relative_l2_mean": float(np.mean(persistence_l2)),
        "inference_ms_mean": float(np.mean(inference_ms)),
        "inference_ms_p95": float(np.percentile(inference_ms, 95)),
        "peak_memory_mib": peak_memory_mib,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "diagnostic_only": True,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "run_manifest.json").write_text(json.dumps({
        "hdf5": str(args.hdf5), "model": args.model, "points": len(indices),
        "k": args.k, "hidden": args.hidden, "processors": args.processors,
        "epochs": args.epochs, "max_transitions": args.max_transitions,
        "seed": args.seed, "diagnostic_only": True, "device": str(device)
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
