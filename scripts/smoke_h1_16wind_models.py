"""Run one real 70k transition through every model before long training."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.dynamic_cfd import DynamicCFDOneStepDataset, DynamicStateNormalizer, load_trajectory_manifest
from dynamic_cfd.graph_baselines import build_graph_model
from dynamic_cfd.training import weighted_masked_mse
from models.DynamicTransolver import Model, load_geopt_backbone


GEOPT = Path("/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt")
GEOPT_SHA256 = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


def model_args() -> Namespace:
    return Namespace(
        fun_dim=11, space_dim=3, state_dim=4, boundary_dim=8, n_hidden=256,
        n_heads=8, n_layers=8, mlp_ratio=2, out_dim=4, slice_num=32,
        dropout=0.0, act="gelu", geotype="unstructured", shapelist=None,
        checkpoint=False, unified_pos=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=70000)
    parser.add_argument("--normalizer-path", type=Path)
    parser.add_argument("--u-ref", type=float, default=8.0)
    parser.add_argument("--l-ref", type=float, default=1.82325)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--models", nargs="+", default=["dynamic_geopt", "dynamic_scratch", "mgn_knn", "sdf_gns"],
        choices=("dynamic_geopt", "dynamic_scratch", "mgn_knn", "sdf_gns"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    manifest = load_trajectory_manifest(args.manifest, require_production_eligible=True)
    if args.normalizer_path is None:
        normalizer = DynamicStateNormalizer.fit_from_manifest(
            manifest, u_ref_m_per_s=args.u_ref, l_ref_m=args.l_ref,
            p_farfield_kinematic=0.0, subset_points=args.points, subset_seed=20260803,
        )
    else:
        normalizer = DynamicStateNormalizer.from_dict(
            json.loads(args.normalizer_path.read_text(encoding="utf-8"))
        )
        if normalizer.state_dim != 4:
            raise ValueError("full-point smoke expects four state channels")
        if normalizer.u_ref_m_per_s != args.u_ref or normalizer.l_ref_m != args.l_ref:
            raise ValueError("frozen normalizer reference scales do not match arguments")
    dataset = DynamicCFDOneStepDataset(
        manifest, "train", normalizer, subset_points=args.points, subset_seed=20260803,
    )
    raw = dataset[0]
    batch = {key: value.unsqueeze(0).to(device) for key, value in raw.items() if isinstance(value, torch.Tensor) and key not in {"time_index", "time_current", "time_next"}}
    rows = []
    loaded = None
    for name in args.models:
        if name in {"dynamic_geopt", "dynamic_scratch"}:
            model = Model(model_args())
        else:
            model = build_graph_model(
                raw["query_xyz"].numpy(), model=name, k=16, hidden=96, processors=3,
            )
        if name == "dynamic_geopt":
            loaded = load_geopt_backbone(model, GEOPT, expected_sha256=GEOPT_SHA256)
        model.to(device).train()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        prediction = model(batch["query_xyz"], batch["static_fx"], batch["previous_state"], batch["boundary_feat"])
        loss = weighted_masked_mse(prediction, batch["target_state"], batch["loss_mask"], batch["loss_weight"])
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rows.append({
            "model": name,
            "loss": float(loss.detach()),
            "finite_prediction": bool(torch.isfinite(prediction).all()),
            "seconds_forward_backward": time.perf_counter() - started,
            "peak_memory_mib": 0.0 if device.type != "cuda" else torch.cuda.max_memory_allocated(device) / 1024**2,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        })
        model.cpu()
        del model, prediction, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    dataset.close()
    payload = {
        "points": args.points,
        "device": str(device),
        "normalizer_path": None if args.normalizer_path is None else str(args.normalizer_path.resolve()),
        "geopt_load": loaded,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
