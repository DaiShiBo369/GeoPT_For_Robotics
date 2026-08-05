#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.realpde_adapter import load_hdf5


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a public transient benchmark HDF5 contract")
    parser.add_argument("input", type=Path)
    parser.add_argument("--source", default="unknown")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sequence = load_hdf5(args.input, source=args.source)
    report = {
        "source": sequence.source,
        "transitions": sequence.transitions,
        "points": int(sequence.points.shape[0]),
        "state_shape": list(sequence.state.shape),
        "boundary_shape": list(sequence.boundary.shape),
        "static_fx_shape": list(sequence.static_fx.shape),
        "time_interval": [float(sequence.times[0]), float(sequence.times[-1])],
        "note": "tensor-contract validation only; no claim of physical equivalence",
    }
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
