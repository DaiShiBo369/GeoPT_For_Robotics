#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE = Path("/essfs10/daishibo/workspaces/geopt-h1-g1-20pose")
RUN_ROOT = Path("/essfs10/daishibo/data/geopt_robotics_runs/h1_g1_20pose_v1")
AUDIT = RUN_ROOT / "audit"
CONFIG = WORKSPACE / "configs/h1_g1_20pose.yaml"
PYTHON = Path("/Node10_nvme/iat2/miniconda3/envs/direct3d/bin/python")
SEEDS = (17, 29, 43)
INITIALIZATIONS = ("pretrained", "scratch")
STATUS = RUN_ROOT / "experiment_status.json"
MAX_EXPORT_LOAD = 110.0


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(status: dict) -> None:
    status["updated_at_utc"] = now()
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(STATUS)


def run_logged(status: dict, stage: str, command: list[str], env: dict | None = None) -> None:
    logs = RUN_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{stage}.log"
    status["state"] = stage
    write_status(status)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(
            command, cwd=WORKSPACE, env=env, stdout=stream, stderr=subprocess.STDOUT,
            text=True, check=False,
        )
    if process.returncode:
        raise RuntimeError(f"Stage {stage} failed with return code {process.returncode}; see {log}")


def cli(*args: str) -> list[str]:
    return [str(PYTHON), "-m", "geopt_robotics.cli", "--config", str(CONFIG), *args]


def wait_for_cfd(status: dict) -> None:
    source = AUDIT / "missing_g1_solve_status.json"
    while True:
        value = read_json(source) if source.exists() else {}
        if value.get("state") == "completed":
            status["cfd_status"] = value
            write_status(status)
            return
        if value.get("state") in {"failed", "audit_failed"}:
            raise RuntimeError(f"Missing G1 CFD job failed: {value}")
        status["state"] = "waiting_for_20pose_cfd"
        status["cfd_status"] = value
        write_status(status)
        time.sleep(60)


def dataset_complete() -> bool:
    manifest = RUN_ROOT / "dataset/manifest.json"
    if not manifest.exists():
        return False
    rows = read_json(manifest).get("cases", [])
    keys = {(row.get("robot"), row.get("phase")) for row in rows}
    geometry_hashes = {row.get("geometry_sha256") for row in rows}
    split_counts = Counter(row.get("split") for row in rows)
    def matches_manifest(row: dict) -> bool:
        path = Path(row.get("path", ""))
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == row.get("dataset_sha256")
    return (
        len(rows) == 20
        and split_counts == {"train": 14, "validation": 2, "test": 4}
        and len(keys) == 20
        and len(geometry_hashes) == 20
        and all(matches_manifest(row) for row in rows)
    )


def wait_for_cpu_capacity(status: dict) -> None:
    while os.getloadavg()[0] > MAX_EXPORT_LOAD:
        status["state"] = "waiting_for_export_cpu"
        status["load_1m"] = os.getloadavg()[0]
        write_status(status)
        time.sleep(60)


def available_gpu() -> int | None:
    process = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    if process.returncode:
        return None
    candidates = []
    for line in process.stdout.splitlines():
        index, free_mib, utilization = (int(value.strip()) for value in line.split(","))
        if free_mib >= 50000 and utilization <= 30:
            candidates.append((utilization, -free_mib, index))
    return min(candidates)[2] if candidates else None


def wait_for_gpu(status: dict) -> int:
    while True:
        gpu = available_gpu()
        if gpu is not None:
            return gpu
        status["state"] = "waiting_for_gpu"
        write_status(status)
        time.sleep(60)


def training_complete(initialization: str, seed: int) -> bool:
    root = RUN_ROOT / f"models/volume/{initialization}/seed_{seed}"
    return (root / "best.pt").is_file() and (root / "history.json").is_file() and (root / "train_summary.json").is_file()


def evaluation_complete(initialization: str, seed: int) -> bool:
    return (RUN_ROOT / f"metrics/volume/{initialization}/seed_{seed}.json").is_file()


def main() -> int:
    status = read_json(STATUS) if STATUS.exists() else {"started_at_utc": now(), "runs": {}}
    try:
        wait_for_cfd(status)
        run_logged(status, "audit_pose_cfd", [str(PYTHON), "scripts/audit_pose_cfd_inputs.py"])
        audit = read_json(AUDIT / "pose_cfd_inventory.json")
        if audit["training_ready_count"] != 20:
            raise RuntimeError(f"Training-ready CFD count is {audit['training_ready_count']}, expected 20")
        run_logged(status, "audit_all_cfd", [str(PYTHON), "scripts/audit_all_cfd_assets.py"])
        if not dataset_complete():
            wait_for_cpu_capacity(status)
            run_logged(status, "export_pose_dataset", cli("export-pose-dataset"))

        for seed in SEEDS:
            for initialization in INITIALIZATIONS:
                key = f"{initialization}_seed_{seed}"
                if not training_complete(initialization, seed):
                    gpu = wait_for_gpu(status)
                    status["runs"][key] = {"state": "training", "gpu": gpu, "started_at_utc": now()}
                    write_status(status)
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(WORKSPACE / "src")
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                    run_logged(status, f"train_{key}", cli(
                        "train", "--task", "volume", "--initialization", initialization,
                        "--seed", str(seed),
                    ), env=env)
                    status["runs"][key]["state"] = "trained"
                    status["runs"][key]["finished_at_utc"] = now()
                    write_status(status)
                if not evaluation_complete(initialization, seed):
                    gpu = wait_for_gpu(status)
                    env = os.environ.copy()
                    env["PYTHONPATH"] = str(WORKSPACE / "src")
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                    run_logged(status, f"evaluate_{key}", cli(
                        "evaluate", "--task", "volume", "--initialization", initialization,
                        "--seed", str(seed),
                    ), env=env)

        run_logged(status, "plot_pose_convergence", cli("plot-pose-convergence"))
        for initialization in INITIALIZATIONS:
            run_logged(status, f"plot_test_{initialization}", cli(
                "plot-error-map", "--task", "volume", "--initialization", initialization,
                "--seed", "17",
            ))
        run_logged(status, "pose_report", cli("pose-report"))
        status["state"] = "completed"
        status["finished_at_utc"] = now()
        write_status(status)
        (RUN_ROOT / "EXPERIMENT_COMPLETE").write_text(now() + "\n", encoding="ascii")
        return 0
    except Exception as error:
        status["state"] = "failed"
        status["error"] = f"{type(error).__name__}: {error}"
        write_status(status)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
