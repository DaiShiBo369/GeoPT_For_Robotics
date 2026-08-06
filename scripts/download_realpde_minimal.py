#!/usr/bin/env python3
"""Download one official RealPDEBench controlled-cylinder Arrow shard.

This is the smallest useful acquisition for schema inspection and adapter
smoke tests.  It intentionally does not download the full 176 GB scenario.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "AI4Science-WestlakeU/RealPDEBench"
METADATA = (
    "version.json",
    "controlled_cylinder/channels.json",
    "controlled_cylinder/in_dist_test_params_real.json",
    "controlled_cylinder/out_dist_test_params_real.json",
    "controlled_cylinder/remain_params_real.json",
    "controlled_cylinder/hf_dataset/train_index_real.json",
    "controlled_cylinder/hf_dataset/val_index_real.json",
    "controlled_cylinder/hf_dataset/test_index_real.json",
    "controlled_cylinder/hf_dataset/real/dataset_info.json",
    "controlled_cylinder/hf_dataset/real/state.json",
)
DEFAULT_SHARD = "controlled_cylinder/hf_dataset/real/data-00045-of-00051.arrow"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", default=DEFAULT_SHARD)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    records = []
    for filename in (*METADATA, args.shard):
        downloaded = Path(hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            local_dir=args.output,
            endpoint=args.endpoint,
        ))
        records.append({
            "filename": filename,
            "path": str(downloaded.resolve()),
            "bytes": downloaded.stat().st_size,
            "sha256": sha256(downloaded),
        })
    manifest = {
        "repo_id": REPO_ID,
        "scenario": "controlled_cylinder",
        "dataset_type": "real",
        "partial_download": True,
        "files": records,
        "total_bytes": sum(record["bytes"] for record in records),
    }
    (args.output / "MINIMAL_DOWNLOAD_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
