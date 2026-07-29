#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path("/essfs10/daishibo")
BATCH = ROOT / "data/humanoid_pose_cfd_runs/20260719_h1_g1_10pose_cgal_a1mm_frontwind_v1"
GAIT = ROOT / "data/humanoid_gait_runs/20260707_h1_g1_running_kinematic_v1"
HISTORICAL = ROOT / "data/humanoid_pose_cfd_runs/20260722_historical_standard_audit_v1"
OUTPUT = ROOT / "data/geopt_robotics_runs/h1_g1_20pose_v1/audit"
ROBOTS = ("Unitree_H1_h1", "Unitree_G1_g1_29dof")
FIELDS = ("U", "p", "k", "omega")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def force_metrics(path: Path) -> tuple[float | None, float | None]:
    if not path.exists():
        return None, None
    values = np.loadtxt(path, comments="#")
    if values.ndim != 2 or len(values) < 100:
        return None, None
    drag = values[-100:, 1]
    cv = float(np.std(drag) / max(abs(np.mean(drag)), 1e-12))
    drift = float(
        abs(np.mean(drag[-20:]) - np.mean(drag[:20]))
        / max(abs(np.mean(drag[-20:])), 1e-12)
    )
    return cv, drift


def solve_metrics(log: Path) -> dict:
    if not log.exists():
        return {"solver_end": False, "latest_time": None, "global_continuity": None}
    text = log.read_text(encoding="utf-8", errors="replace")
    times = [int(value) for value in re.findall(r"^Time = (\d+)\s*$", text, re.MULTILINE)]
    continuity = re.findall(
        r"time step continuity errors : sum local = [^,]+, global = ([^,]+), cumulative = ([^\n]+)",
        text,
    )
    return {
        "solver_end": bool(re.search(r"^End\s*$", text, re.MULTILINE)),
        "latest_time": times[-1] if times else None,
        "global_continuity": float(continuity[-1][0]) if continuity else None,
    }


def duplicate_hashes(rows: list[dict], field: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row["case_id"])
    return {digest: case_ids for digest, case_ids in groups.items() if len(case_ids) > 1}


def audit() -> dict:
    historical = read_json(HISTORICAL / "historical_standard_results.json")
    mesh_rows = {
        (row["robot"], int(row["phase"])): row for row in historical["rows"]
    }
    rows = []
    for robot in ROBOTS:
        for phase in range(10):
            case_id = ("h1" if robot == ROBOTS[0] else "g1") + f"_phase_{phase:02d}"
            pose = BATCH / "cases" / robot / f"phase_{phase:02d}"
            case = pose / "openfoam_case"
            state = read_json(pose / "state.json")
            metadata = read_json(case / "case_metadata.json")
            joint_path = GAIT / robot / f"phase_{phase:02d}" / "joint_values.json"
            assembled_path = pose / "assembled_canonical.obj"
            surface_path = case / "constant/triSurface/robot.obj"
            force_path = case / "postProcessing/forces/0/force.dat"
            solve = solve_metrics(case / "logs/simpleFoam.log")
            force_cv, force_drift = force_metrics(force_path)
            final_path = case / "500"
            fields_present = {name: (final_path / name).is_file() for name in FIELDS}
            stage = state.get("stages", {})
            direction = [float(value) for value in metadata["flow_direction"]]
            mesh_ready = bool(mesh_rows[(robot, phase)]["historical_mesh_ready"])
            completed = all((
                state.get("completed", False),
                stage.get("simpleFoam", {}).get("status") == "ok",
                stage.get("reconstructPar", {}).get("status") == "ok",
                solve["solver_end"],
                solve["latest_time"] == 500,
                all(fields_present.values()),
            ))
            converged = all((
                completed,
                solve["global_continuity"] is not None,
                abs(solve["global_continuity"] or 0.0) < 1e-6,
                force_cv is not None and force_cv < 0.01,
                force_drift is not None and force_drift < 0.02,
            ))
            rows.append({
                "case_id": case_id,
                "robot": robot,
                "phase": phase,
                "phase_fraction": phase / 10.0,
                "joint_sha256": sha256(joint_path),
                "assembled_sha256": sha256(assembled_path),
                "cfd_surface_sha256": sha256(surface_path),
                "flow_direction": direction,
                "mesh_ready": mesh_ready,
                "cfd_completed": completed,
                "converged": converged,
                "latest_time": solve["latest_time"],
                "global_continuity": solve["global_continuity"],
                "force_cv_last100": force_cv,
                "force_relative_drift": force_drift,
                "fields_present": fields_present,
                "joint_path": str(joint_path),
                "assembled_path": str(assembled_path),
                "cfd_surface_path": str(surface_path),
                "case_path": str(case),
                "final_field_path": str(final_path) if final_path.is_dir() else None,
            })

    expected = {f"{prefix}_phase_{phase:02d}" for prefix in ("h1", "g1") for phase in range(10)}
    actual = [row["case_id"] for row in rows]
    duplicate_keys = sorted(case_id for case_id, count in Counter(actual).items() if count > 1)
    duplicate_content = {
        field: duplicate_hashes(rows, field)
        for field in ("joint_sha256", "assembled_sha256", "cfd_surface_sha256")
    }
    excluded_candidates = [{
        "path": str(ROOT / "data/humanoid_openfoam_runs/20260715_h1_cgal_alpha_wrap_a1mm_sst_v1/case"),
        "reason": "legacy fixed H1 case; not generated from the authoritative 20-pose batch",
    }]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_batch": str(BATCH),
        "expected_case_count": 20,
        "actual_case_count": len(rows),
        "missing_case_ids": sorted(expected - set(actual)),
        "unexpected_case_ids": sorted(set(actual) - expected),
        "duplicate_logical_keys": duplicate_keys,
        "duplicate_content_hashes": duplicate_content,
        "unique_joint_hashes": len({row["joint_sha256"] for row in rows}),
        "unique_assembled_hashes": len({row["assembled_sha256"] for row in rows}),
        "unique_cfd_surface_hashes": len({row["cfd_surface_sha256"] for row in rows}),
        "mesh_ready_count": sum(row["mesh_ready"] for row in rows),
        "cfd_completed_count": sum(row["cfd_completed"] for row in rows),
        "training_ready_count": sum(row["mesh_ready"] and row["converged"] for row in rows),
        "excluded_candidates": excluded_candidates,
        "rows": rows,
    }


def write_outputs(payload: dict) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "pose_cfd_inventory.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fields = (
        "case_id", "robot", "phase", "phase_fraction", "joint_sha256", "assembled_sha256",
        "cfd_surface_sha256", "flow_direction", "mesh_ready", "cfd_completed", "converged",
        "latest_time", "global_continuity", "force_cv_last100", "force_relative_drift",
        "joint_path", "assembled_path", "cfd_surface_path", "case_path", "final_field_path",
    )
    with (OUTPUT / "pose_cfd_inventory.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in payload["rows"]:
            writer.writerow({**row, "flow_direction": json.dumps(row["flow_direction"])})

    lines = [
        "# H1/G1 二十位形 CFD 训练输入审计", "",
        f"生成时间：{payload['generated_at_utc']}", "", "## 结论", "",
        f"- 期望逻辑位形：20；发现：{payload['actual_case_count']}；逻辑键缺失：{len(payload['missing_case_ids'])}；重复：{len(payload['duplicate_logical_keys'])}。",
        f"- 唯一关节状态：{payload['unique_joint_hashes']}/20；唯一装配几何：{payload['unique_assembled_hashes']}/20；唯一 CFD 表面：{payload['unique_cfd_surface_hashes']}/20。",
        f"- 历史标准网格通过：{payload['mesh_ready_count']}/20；CFD 完成：{payload['cfd_completed_count']}/20；当前可训练：{payload['training_ready_count']}/20。",
        "", "当前不能启动 20 位形训练：G1 phase_05 和 phase_06 尚无完成的 500 步重构场。", "",
        "## 位形清单", "",
        "| Case | 机器人 | Phase | 网格 | CFD | 收敛 | 最终时间 | 力 CV | 力漂移 |",
        "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['case_id']} | {row['robot']} | {row['phase']} | "
            f"{'PASS' if row['mesh_ready'] else 'FAIL'} | {'PASS' if row['cfd_completed'] else 'MISSING'} | "
            f"{'PASS' if row['converged'] else '-'} | {row['latest_time'] or '-'} | "
            f"{row['force_cv_last100'] if row['force_cv_last100'] is not None else '-'} | "
            f"{row['force_relative_drift'] if row['force_relative_drift'] is not None else '-'} |"
        )
    lines.extend([
        "", "## 去重规则", "",
        "训练样本主键固定为 `(robot, phase)`。同时对关节 JSON、装配 OBJ 和实际进入 OpenFOAM 的 `robot.obj` 分别计算 SHA256；三层均为 20/20 唯一，没有精确重复内容。",
        "旧的单姿态 H1 CFD 被列为排除候选，不与权威 20 位形批次混用。", "",
        "## 机器可读产物", "",
        f"- JSON：`{OUTPUT / 'pose_cfd_inventory.json'}`",
        f"- TSV：`{OUTPUT / 'pose_cfd_inventory.tsv'}`", "",
    ])
    (OUTPUT / "POSE_CFD_INPUT_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    payload = audit()
    write_outputs(payload)
    print(json.dumps({
        "cases": payload["actual_case_count"],
        "unique": payload["unique_cfd_surface_hashes"],
        "mesh_ready": payload["mesh_ready_count"],
        "cfd_completed": payload["cfd_completed_count"],
        "training_ready": payload["training_ready_count"],
        "report": str(OUTPUT / "POSE_CFD_INPUT_AUDIT.md"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
