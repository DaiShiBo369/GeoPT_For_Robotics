from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dynamic_cfd.production import validate_production_contract


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the formal H1/G1 dynamic CFD contract")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--contract",
        type=Path,
        default=REPO_ROOT / "configs/h1_g1_dynamic_v0.yaml",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_production_contract(args.manifest, args.contract)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
