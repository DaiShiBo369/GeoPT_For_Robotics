#!/usr/bin/env python3
"""Build a manifest whose trajectories explicitly admit only audited transitions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def longest_run(indices: list[int]) -> int:
    best = run = 0
    previous = None
    for index in indices:
        run = run + 1 if previous is not None and index == previous + 1 else 1
        best = max(best, run)
        previous = index
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-transitions", type=int, default=100)
    parser.add_argument("--minimum-rollout-segment", type=int, default=25)
    args = parser.parse_args()

    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    rows = list(csv.DictReader(args.audit_csv.open(encoding="utf-8")))
    accepted: dict[str, list[int]] = {}
    rejected: dict[str, list[int]] = {}
    for row in rows:
        destination = accepted if row["accepted"] == "True" else rejected
        destination.setdefault(row["trajectory_id"], []).append(int(row["frame"]))

    quality_audit_sha256 = sha256(args.audit_csv)
    report = {"trajectories": {}}
    for entry in source["trajectories"]:
        trajectory_id = entry["trajectory_id"]
        good = sorted(accepted.get(trajectory_id, []))
        bad = sorted(rejected.get(trajectory_id, []))
        longest = longest_run(good)
        if len(good) < args.minimum_transitions:
            raise ValueError(f"{trajectory_id} retains {len(good)} transitions < {args.minimum_transitions}")
        if longest < args.minimum_rollout_segment:
            raise ValueError(
                f"{trajectory_id} longest clean rollout is {longest} < {args.minimum_rollout_segment}"
            )
        entry["transition_quality"] = {
            "audit_path": str(args.audit_csv.resolve()),
            "audit_sha256": quality_audit_sha256,
            "accepted_transition_indices": good,
            "rejected_transition_indices": bad,
        }
        report["trajectories"][trajectory_id] = {
            "accepted_transitions": len(good),
            "rejected_transitions": len(bad),
            "longest_clean_rollout": longest,
        }
    source["dataset_metadata"] = dict(source.get("dataset_metadata", {}))
    source["dataset_metadata"]["transition_quality_filter"] = {
        "audit_csv": str(args.audit_csv.resolve()),
        "audit_sha256": quality_audit_sha256,
        "minimum_transitions": args.minimum_transitions,
        "minimum_rollout_segment": args.minimum_rollout_segment,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    report["manifest"] = str(args.output.resolve())
    report["manifest_sha256"] = sha256(args.output)
    (args.output.parent / "CLEAN_TRANSITION_DATASET_REPORT.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
