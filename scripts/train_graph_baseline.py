#!/usr/bin/env python3
"""Train an adapted Eulerian MGN/SDF-GNS baseline on the H1 sequence.

The default smoke settings are intentionally small.  A full 30k/1000 run is
explicitly requested with ``--points 30000 --epochs 1000`` and is not started
implicitly by this script.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dynamic_cfd.diagnostic_overfit import fit_diagnostic_normalizer, load_diagnostic_sequence
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train H1 Eulerian graph baseline")
    p.add_argument("--hdf5", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", choices=("mgn_knn", "sdf_gns"), required=True)
    p.add_argument("--points", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--processors", type=int, default=2)
    p.add_argument("--history", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model == "mgn_knn" and args.history != 1:
        raise SystemExit("mgn_knn requires --history 1; use sdf_gns for history ablations")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with __import__("h5py").File(args.hdf5, "r") as handle:
        u_ref = float(handle.attrs["u_ref_m_per_s"])
        l_ref = float(handle.attrs["l_ref_m"])
    normalizer = fit_diagnostic_normalizer(str(args.hdf5), u_ref_m_per_s=u_ref, l_ref_m=l_ref)
    sequence = load_diagnostic_sequence(str(args.hdf5), normalizer, point_count=args.points)
    points = sequence["query_xyz"]
    model = build_graph_model(points, model=args.model, k=args.k, hidden=args.hidden,
                              processors=args.processors, history=args.history)
    device = torch.device(args.device)
    model.to(device)
    data = {key: torch.from_numpy(np.ascontiguousarray(sequence[key])).to(device)
            for key in ("query_xyz", "static_fx", "boundary_feat", "state", "active_mask", "loss_weight")}
    if args.history != 1:
        raise SystemExit("history > 1 requires a stacked-history data loader; use --history 1 for V0")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    transitions = int(data["state"].shape[0] - 1)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        losses = []
        for index in range(transitions):
            previous = data["state"][index:index + 1]
            target = data["state"][index + 1:index + 2]
            prediction = model(data["query_xyz"].unsqueeze(0), data["static_fx"][index + 1:index + 2],
                               previous, data["boundary_feat"][index:index + 1])
            mask = data["active_mask"][index + 1:index + 2]
            weight = data["loss_weight"].unsqueeze(0)
            loss = weighted_masked_mse(prediction, target, mask, weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "train_mse": float(np.mean(losses)),
               "elapsed_seconds": time.perf_counter() - started}
        history.append(row)
        (args.output_dir / "epoch_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(row), flush=True)
    model.eval()
    with torch.inference_mode():
        rel = []
        for index in range(transitions):
            prediction = model(data["query_xyz"].unsqueeze(0), data["static_fx"][index + 1:index + 2],
                               data["state"][index:index + 1], data["boundary_feat"][index:index + 1])
            rel.append(float(weighted_relative_l2(prediction, data["state"][index + 1:index + 2],
                                                   data["active_mask"][index + 1:index + 2],
                                                   data["loss_weight"].unsqueeze(0)).mean()))
    summary = {"model": args.model, "points": args.points, "epochs": args.epochs,
               "transitions": transitions, "relative_l2_mean": float(np.mean(rel)),
               "relative_l2_final": float(rel[-1]), "history": history}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
