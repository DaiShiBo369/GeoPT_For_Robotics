#!/usr/bin/env python3
"""Create a clean full-point manifest, frozen train normalizer, and admission record."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_provider.dynamic_cfd import DynamicStateNormalizer, load_trajectory_manifest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--transition-audit-csv", type=Path, required=True)
    parser.add_argument("--transition-audit-summary", type=Path, required=True)
    parser.add_argument("--official-contract-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--u-ref", type=float, default=8.0)
    parser.add_argument("--l-ref", type=float, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean_manifest = args.output_dir / "clean_manifest.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_clean_transition_manifest.py"),
            "--source-manifest", str(args.source_manifest),
            "--audit-csv", str(args.transition_audit_csv),
            "--output", str(clean_manifest),
            "--minimum-transitions", "199",
            "--minimum-rollout-segment", "199",
        ],
        check=True,
    )
    manifest = load_trajectory_manifest(
        clean_manifest,
        require_production_eligible=True,
        require_hashes=True,
        verify_hashes=False,
    )
    normalizer = DynamicStateNormalizer.fit_from_manifest(
        manifest,
        u_ref_m_per_s=args.u_ref,
        l_ref_m=args.l_ref,
        p_farfield_kinematic=0.0,
        subset_points=250000,
        subset_seed=20260803,
    )
    normalizer_path = args.output_dir / "train_only_normalizer_250k.json"
    normalizer_path.write_text(json.dumps(normalizer.to_dict(), indent=2) + "\n", encoding="utf-8")

    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    summary = json.loads(args.transition_audit_summary.read_text(encoding="utf-8"))
    accepted = sum(len(record.accepted_transition_indices or ()) for record in manifest.records)
    expected = 199 * len(manifest.records)
    if accepted != expected or summary["transition_count"] != expected:
        raise RuntimeError(f"unexpected accepted transition count: {accepted}/{expected}")
    report = {
        "status": "passed",
        "purpose": "H1 16-wind full-250k four-model epoch-budget comparison",
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": sha256(args.source_manifest),
        "official_contract_audit": str(args.official_contract_audit.resolve()),
        "official_contract_audit_sha256": sha256(args.official_contract_audit),
        "transition_audit_csv": str(args.transition_audit_csv.resolve()),
        "transition_audit_csv_sha256": sha256(args.transition_audit_csv),
        "transition_audit_summary": str(args.transition_audit_summary.resolve()),
        "transition_audit_summary_sha256": sha256(args.transition_audit_summary),
        "clean_manifest": str(clean_manifest.resolve()),
        "clean_manifest_sha256": sha256(clean_manifest),
        "frozen_train_normalizer": str(normalizer_path.resolve()),
        "frozen_train_normalizer_sha256": sha256(normalizer_path),
        "point_count": 250000,
        "accepted_transition_count": accepted,
        "expected_transition_count": expected,
        "split_counts": {
            split: len(manifest.records_for_split(split))
            for split in ("train", "validation", "test")
        },
        "sampling_method": "finite_volume_containing_cell_value_v1",
        "fidelity_scope": source.get("dataset_metadata", {}).get("fidelity_class"),
        "notes": [
            "No cache is materialized: each update uses all 250000 source HDF5 points.",
            "The frozen normalizer uses train trajectories only.",
            "The official contract audit verified source HDF5 hashes before admission.",
        ],
    }
    report_path = args.output_dir / "FULLPOINT_DATA_ADMISSION_REPORT.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
