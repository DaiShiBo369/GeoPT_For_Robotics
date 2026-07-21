#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$ROOT/configs/h1_a1mm_16wind.yaml"
RUN_ROOT="/essfs10/daishibo/data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2"
PYTHON="/Node10_nvme/iat2/miniconda3/envs/direct3d/bin/python"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$ROOT"

while [[ ! -f "$RUN_ROOT/cases/u4_yaw_p0/convergence.json" ]]; do
    sleep 30
done

"$PYTHON" - <<'PY'
import json
from pathlib import Path
path = Path("/essfs10/daishibo/data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/cases/u4_yaw_p0/convergence.json")
if not json.loads(path.read_text())["accepted"]:
    raise SystemExit("Pilot u4_yaw_p0 did not pass convergence gates")
PY

"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" run-cfd-matrix --workers 1 \
    > "$RUN_ROOT/cfd_matrix.stdout.log" 2>&1

"$PYTHON" - <<'PY'
import json
from pathlib import Path
root = Path("/essfs10/daishibo/data/geopt_robotics_runs/h1_a1mm_16wind_headwind_v2/cases")
rows = {}
for path in sorted(root.glob("*/convergence.json")):
    rows[path.parent.name] = json.loads(path.read_text())
accepted = sum(bool(row.get("accepted")) for row in rows.values())
if accepted != 16:
    raise SystemExit(f"Refusing dataset export: accepted {accepted}/16 CFD cases")
PY

"$PYTHON" -m geopt_robotics.cli --config "$CONFIG" export-dataset \
    > "$RUN_ROOT/export_dataset.stdout.log" 2>&1

date -u +%FT%TZ > "$RUN_ROOT/CFD_DATASET_COMPLETE"
