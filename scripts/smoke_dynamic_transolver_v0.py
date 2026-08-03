from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.DynamicTransolver import Model, load_geopt_backbone


DEFAULT_SHA256 = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the V0 dynamic Transolver")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", default=DEFAULT_SHA256)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def model_args() -> Namespace:
    return Namespace(
        fun_dim=11,
        space_dim=3,
        state_dim=6,
        boundary_dim=8,
        n_hidden=256,
        n_heads=8,
        n_layers=8,
        mlp_ratio=2,
        out_dim=6,
        slice_num=32,
        dropout=0.0,
        act="gelu",
        geotype="unstructured",
        shapelist=None,
        checkpoint=False,
        unified_pos=False,
    )


def main() -> None:
    args = parse_args()
    if args.points <= 0:
        raise ValueError("--points must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = Model(model_args())
    load_manifest = load_geopt_backbone(model, args.checkpoint, args.expected_sha256)
    model.to(device).train()

    query_xyz = torch.randn(1, args.points, 3, device=device)
    static_fx = torch.randn(1, args.points, 11, device=device)
    previous_state = torch.randn(1, args.points, 6, device=device)
    boundary_feat = torch.randn(1, args.points, 8, device=device)
    target = torch.randn_like(previous_state)

    prediction = model(query_xyz, static_fx, previous_state, boundary_feat)
    initial_persistence_error = torch.max(torch.abs(prediction - previous_state))
    loss = torch.mean((prediction - target) ** 2)
    loss.backward()

    result = {
        "status": "passed",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "points": args.points,
        "prediction_shape": list(prediction.shape),
        "prediction_finite": bool(torch.isfinite(prediction).all()),
        "loss": float(loss.detach()),
        "initial_persistence_max_abs_error": float(initial_persistence_error.detach()),
        "output_head_gradient_l1": float(model.output_proj.weight.grad.abs().sum()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "load_manifest": load_manifest,
    }
    if not result["prediction_finite"]:
        raise RuntimeError("DynamicTransolver produced non-finite values")
    if result["initial_persistence_max_abs_error"] != 0.0:
        raise RuntimeError("Zero-initialized V0 model did not start from persistence")
    if result["output_head_gradient_l1"] <= 0.0:
        raise RuntimeError("Dynamic output head received no gradient")

    payload = json.dumps(result, indent=2)
    print(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
