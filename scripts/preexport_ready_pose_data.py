#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


WORKSPACE = Path("/essfs10/daishibo/workspaces/geopt-h1-g1-20pose")
RUN_ROOT = Path("/essfs10/daishibo/data/geopt_robotics_runs/h1_g1_20pose_v1")
INVENTORY = RUN_ROOT / "audit/pose_cfd_inventory.json"
PYTHON = "/Node10_nvme/iat2/miniconda3/envs/direct3d/bin/python"


def main() -> int:
    rows = json.loads(INVENTORY.read_text(encoding="utf-8"))["rows"]
    ready = [row for row in rows if row["mesh_ready"] and row["converged"]]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORKSPACE / "src")
    env["MPLCONFIGDIR"] = "/tmp/matplotlib-h1-g1-20pose"
    for index, row in enumerate(ready, 1):
        print(f"[{index}/{len(ready)}] {row['case_id']}", flush=True)
        process = subprocess.run([
            PYTHON, "-m", "geopt_robotics.cli", "--config",
            str(WORKSPACE / "configs/h1_g1_20pose.yaml"),
            "export-pose-dataset", "--case-id", row["case_id"],
        ], cwd=WORKSPACE, env=env, stdout=subprocess.DEVNULL, check=False)
        if process.returncode:
            return process.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
