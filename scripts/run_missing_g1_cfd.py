#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/essfs10/daishibo")
PIPELINE = ROOT / "workspaces/humanoid-pose-cfd-batch/src"
BATCH = ROOT / "data/humanoid_pose_cfd_runs/20260719_h1_g1_10pose_cgal_a1mm_frontwind_v1"
HISTORICAL = ROOT / "data/humanoid_pose_cfd_runs/20260722_historical_standard_audit_v1"
OUTPUT = ROOT / "data/geopt_robotics_runs/h1_g1_20pose_v1/audit"
ROBOT = "Unitree_G1_g1_29dof"
PHASES = (5, 6)
MAX_LOAD = 128.0

sys.path.insert(0, str(PIPELINE))
import run_batch  # noqa: E402


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def wait_for_capacity(status: dict) -> None:
    while os.getloadavg()[0] > MAX_LOAD:
        status["state"] = "waiting_for_load"
        status["load_1m"] = os.getloadavg()[0]
        status["updated_at_utc"] = now()
        write_json(OUTPUT / "missing_g1_solve_status.json", status)
        time.sleep(60)


def main() -> int:
    historical = read_json(HISTORICAL / "historical_standard_results.json")
    historical_rows = {
        (row["robot"], int(row["phase"])): row for row in historical["rows"]
    }
    status = {
        "started_at_utc": now(),
        "state": "queued",
        "robot": ROBOT,
        "phases": {str(phase): "queued" for phase in PHASES},
    }
    write_json(OUTPUT / "missing_g1_solve_status.json", status)

    for phase in PHASES:
        mesh = historical_rows[(ROBOT, phase)]
        if not mesh["historical_mesh_ready"]:
            raise RuntimeError(f"G1 phase_{phase:02d} did not pass the historical mesh gate")
        wait_for_capacity(status)
        pose = BATCH / "cases" / ROBOT / f"phase_{phase:02d}"
        state_path = pose / "state.json"
        state = read_json(state_path)
        previous = state.get("stages", {}).get("checkMesh")
        if previous and previous.get("status") != "ok":
            state["stages"]["checkMesh_allTopology_allGeometry"] = previous
        state["stages"]["checkMesh"] = {
            "status": "ok",
            "returncode": mesh["historical_checkMesh_returncode"],
            "seconds": mesh["historical_checkMesh_seconds"],
            "log": mesh["historical_checkMesh_log"],
            "acceptance_standard": "default checkMesh: Mesh OK",
            "finished_at_utc": now(),
        }
        state["completed"] = False
        write_json(state_path, state)
        status["state"] = "running"
        status["phases"][str(phase)] = "running"
        status["updated_at_utc"] = now()
        write_json(OUTPUT / "missing_g1_solve_status.json", status)

        run_batch.run_one(BATCH, ROBOT, phase, None)
        final_state = read_json(state_path)
        completed = bool(final_state.get("completed"))
        status["phases"][str(phase)] = "completed" if completed else "failed"
        status["updated_at_utc"] = now()
        write_json(OUTPUT / "missing_g1_solve_status.json", status)
        if not completed:
            status["state"] = "failed"
            write_json(OUTPUT / "missing_g1_solve_status.json", status)
            return 1

    status["state"] = "auditing"
    write_json(OUTPUT / "missing_g1_solve_status.json", status)
    audit = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("audit_pose_cfd_inputs.py"))],
        check=False,
    )
    status["state"] = "completed" if audit.returncode == 0 else "audit_failed"
    status["finished_at_utc"] = now()
    write_json(OUTPUT / "missing_g1_solve_status.json", status)
    return audit.returncode


if __name__ == "__main__":
    raise SystemExit(main())
