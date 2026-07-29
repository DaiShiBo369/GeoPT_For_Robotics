#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/essfs10/daishibo")
POSE_AUDIT = ROOT / "data/geopt_robotics_runs/h1_g1_20pose_v1/audit/pose_cfd_inventory.json"
OUTPUT = ROOT / "data/geopt_robotics_runs/h1_g1_20pose_v1/audit"
STATIC_CORRECT = ROOT / "data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2"
STATIC_REVERSED = ROOT / "data/geopt_robotics_runs/h1_a1mm_16wind_v1"
LEGACY = ROOT / "data/humanoid_openfoam_runs"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def static_rows(root: Path, authority: str, selected: bool) -> list[dict]:
    surface = root / "assets/h1_a1mm_largest.obj"
    surface_hash = sha256(surface)
    rows = []
    for metadata_path in sorted((root / "cases").glob("*/case_metadata.json")):
        case = metadata_path.parent
        metadata = read_json(metadata_path)
        convergence_path = case / "convergence.json"
        convergence = read_json(convergence_path) if convergence_path.exists() else {}
        latest_time = convergence.get("latest_time")
        final_path = case / str(latest_time) if latest_time is not None else None
        fields = {
            field: bool(final_path and (final_path / field).is_file())
            for field in ("U", "p", "k", "omega")
        }
        velocity = [float(value) for value in metadata["velocity_m_s"]]
        rows.append({
            "asset_id": f"{authority}:{metadata['case_id']}",
            "family": authority,
            "robot": "Unitree_H1_h1",
            "pose_identity": "h1_static_a1mm",
            "speed_m_s": float(metadata["speed_m_s"]),
            "yaw_deg": float(metadata["yaw_deg"]),
            "velocity_m_s": velocity,
            "geometry_sha256": surface_hash,
            "physical_key": f"{surface_hash}:{','.join(f'{value:.9g}' for value in velocity)}",
            "completed": bool(convergence.get("accepted")) and all(fields.values()),
            "latest_time": latest_time,
            "selected_for_primary_20pose": False,
            "selected_as_auxiliary": selected,
            "exclusion_reason": None if selected else "opposite/reversed wind convention",
            "case_path": str(case),
            "final_field_path": str(final_path) if final_path and final_path.is_dir() else None,
        })
    return rows


def pose_rows() -> list[dict]:
    inventory = read_json(POSE_AUDIT)
    rows = []
    for source in inventory["rows"]:
        velocity = [float(value) for value in source["flow_direction"]]
        rows.append({
            "asset_id": f"pose_cycle:{source['case_id']}",
            "family": "pose_cycle_5ms",
            "robot": source["robot"],
            "pose_identity": source["case_id"],
            "speed_m_s": 5.0,
            "yaw_deg": 0.0,
            "velocity_m_s": velocity,
            "geometry_sha256": source["cfd_surface_sha256"],
            "physical_key": (
                f"{source['cfd_surface_sha256']}:"
                f"{','.join(f'{value:.9g}' for value in velocity)}"
            ),
            "completed": bool(source["cfd_completed"] and source["converged"]),
            "latest_time": source["latest_time"],
            "selected_for_primary_20pose": True,
            "selected_as_auxiliary": False,
            "exclusion_reason": None,
            "case_path": source["case_path"],
            "final_field_path": source["final_field_path"],
        })
    return rows


def legacy_rows() -> list[dict]:
    rows = []
    for log in sorted(LEGACY.glob("**/logs/simpleFoam.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        times = [int(value) for value in re.findall(r"^Time = (\d+)\s*$", text, re.MULTILINE)]
        rows.append({
            "asset_id": f"legacy:{log.parent.parent.relative_to(LEGACY)}",
            "family": "legacy_diagnostic",
            "robot": "unknown_or_metadata_dependent",
            "pose_identity": "legacy",
            "speed_m_s": None,
            "yaw_deg": None,
            "velocity_m_s": None,
            "geometry_sha256": None,
            "physical_key": None,
            "completed": bool(re.search(r"^End\s*$", text, re.MULTILINE)),
            "latest_time": times[-1] if times else None,
            "selected_for_primary_20pose": False,
            "selected_as_auxiliary": False,
            "exclusion_reason": "legacy/diagnostic lineage; not uniform with the authoritative batches",
            "case_path": str(log.parent.parent),
            "final_field_path": None,
        })
    return rows


def duplicate_groups(rows: list[dict]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for row in rows:
        if row["physical_key"]:
            groups.setdefault(row["physical_key"], []).append(row["asset_id"])
    return {key: value for key, value in groups.items() if len(value) > 1}


def main() -> int:
    pose = pose_rows()
    static_correct = static_rows(STATIC_CORRECT, "h1_static_correct_headwind", True)
    static_reversed = static_rows(STATIC_REVERSED, "h1_static_reversed_wind", False)
    legacy = legacy_rows()
    rows = pose + static_correct + static_reversed + legacy
    selected = [row for row in rows if row["selected_for_primary_20pose"] or row["selected_as_auxiliary"]]
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "all_discovered_solver_assets": len(rows),
            "primary_pose_planned": len(pose),
            "primary_pose_completed": sum(row["completed"] for row in pose),
            "correct_static_multiwind": len(static_correct),
            "correct_static_multiwind_completed": sum(row["completed"] for row in static_correct),
            "reversed_static_excluded": len(static_reversed),
            "legacy_excluded": len(legacy),
            "selected_completed_now": sum(row["completed"] for row in selected),
            "selected_completed_after_g1_fill": len(pose) + len(static_correct),
        },
        "identity_note": {
            "static_h1_geometry_sha256": static_correct[0]["geometry_sha256"],
            "running_h1_phase00_geometry_sha256": pose[0]["geometry_sha256"],
            "same_geometry": static_correct[0]["geometry_sha256"] == pose[0]["geometry_sha256"],
            "interpretation": "static H1 and running-cycle H1 phase_00 are distinct geometries and must not share a pose identity",
        },
        "duplicate_selected_physical_keys": duplicate_groups(selected),
        "rows": rows,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "all_cfd_assets.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    fields = tuple(rows[0])
    with (OUTPUT / "all_cfd_assets.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                "velocity_m_s": json.dumps(row["velocity_m_s"]),
            })

    counts = payload["counts"]
    lines = [
        "# H1/G1 全部 CFD 资产总审计", "",
        f"生成时间：{payload['generated_at_utc']}", "", "## 资产分层", "",
        "| 资产族 | 发现 | 完成 | 主实验用途 |",
        "| --- | ---: | ---: | --- |",
        f"| H1/G1 跑步周期 5 m/s 正面风 | {counts['primary_pose_planned']} | {counts['primary_pose_completed']} | 20 位姿主对比 |",
        f"| H1 静态几何正确风向 16 风况 | {counts['correct_static_multiwind']} | {counts['correct_static_multiwind_completed']} | 独立辅助/消融资产 |",
        f"| H1 静态几何早期反向 16 风况 | {counts['reversed_static_excluded']} | {counts['reversed_static_excluded']} | 排除：风向定义错误 |",
        f"| 更早期 OpenFOAM 诊断 case | {counts['legacy_excluded']} | - | 排除：网格和求解标准不统一 |",
        "", "## 身份边界", "",
        f"- H1 静态几何 SHA256：`{payload['identity_note']['static_h1_geometry_sha256']}`；",
        f"- H1 跑步周期 phase_00 CFD 表面 SHA256：`{payload['identity_note']['running_h1_phase00_geometry_sha256']}`；",
        "- 两者哈希不同，不能因为都被称为 phase 00 就合并为同一几何。", "",
        "## 主实验口径", "",
        "主 GeoPT/from-scratch 对比只使用两台机器人跑步周期的统一 `U=(-5,0,0) m/s` 数据，以隔离位姿/几何泛化。16 个正确风向的静态 H1 风况完整保留，但单独作为辅助数据或后续消融，避免只给 H1 增加风况而引入机器人不平衡。", "",
        f"当前主位姿 CFD 完成 {counts['primary_pose_completed']}/20；正确静态多风况完成 {counts['correct_static_multiwind_completed']}/16。",
        f"所选物理键重复组：{len(payload['duplicate_selected_physical_keys'])}。", "",
        "## 机器可读清单", "",
        f"- JSON：`{OUTPUT / 'all_cfd_assets.json'}`",
        f"- TSV：`{OUTPUT / 'all_cfd_assets.tsv'}`", "",
    ]
    (OUTPUT / "ALL_CFD_ASSETS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"counts": counts, "report": str(OUTPUT / "ALL_CFD_ASSETS_REPORT.md")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
