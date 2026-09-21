#!/usr/bin/env python3
"""Verify the parameter-matched H1 DynamicTransolver and MGN configurations."""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dynamic_cfd.graph_baselines import build_graph_model
from models.DynamicTransolver import Model


def architecture(hidden: int, layers: int, heads: int, slices: int) -> Namespace:
    return Namespace(
        fun_dim=11,
        space_dim=3,
        state_dim=4,
        boundary_dim=8,
        n_hidden=hidden,
        n_heads=heads,
        n_layers=layers,
        mlp_ratio=2,
        out_dim=4,
        slice_num=slices,
        dropout=0.0,
        act="gelu",
        geotype="unstructured",
        shapelist=None,
        checkpoint=False,
        unified_pos=False,
    )


def trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-relative-gap", type=float, default=0.001)
    args = parser.parse_args()

    points = np.random.default_rng(20260816).normal(size=(32, 3)).astype(np.float32)
    mgn = build_graph_model(points, model="mgn_knn", k=16, hidden=96, processors=3)
    matched = Model(architecture(hidden=64, layers=8, heads=4, slices=18))
    full = Model(architecture(hidden=256, layers=8, heads=8, slices=32))
    with torch.no_grad():
        prediction = matched(
            torch.zeros(1, 32, 3),
            torch.zeros(1, 32, 11),
            torch.zeros(1, 32, 4),
            torch.zeros(1, 32, 8),
        )
    if prediction.shape != (1, 32, 4) or not torch.isfinite(prediction).all():
        raise RuntimeError("parameter-matched DynamicTransolver failed the CPU forward check")
    mgn_parameters = trainable_parameters(mgn)
    matched_parameters = trainable_parameters(matched)
    full_parameters = trainable_parameters(full)
    relative_gap = abs(matched_parameters - mgn_parameters) / mgn_parameters
    payload = {
        "mgn_knn": {
            "trainable_parameters": mgn_parameters,
            "hidden": 96,
            "processors": 3,
            "k": 16,
        },
        "dynamic_transolver_param_matched": {
            "trainable_parameters": matched_parameters,
            "hidden": 64,
            "layers": 8,
            "heads": 4,
            "slices": 18,
            "mlp_ratio": 2,
            "initialization": "from_scratch",
        },
        "dynamic_transolver_full": {
            "trainable_parameters": full_parameters,
            "hidden": 256,
            "layers": 8,
            "heads": 8,
            "slices": 32,
            "mlp_ratio": 2,
        },
        "absolute_parameter_gap": matched_parameters - mgn_parameters,
        "relative_parameter_gap": relative_gap,
        "max_allowed_relative_gap": args.max_relative_gap,
        "cpu_forward_check": {"shape": list(prediction.shape), "finite": True},
    }
    if relative_gap > args.max_relative_gap:
        raise RuntimeError(
            f"parameter gap {relative_gap:.6%} exceeds {args.max_relative_gap:.6%}"
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
