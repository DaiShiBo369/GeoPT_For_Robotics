#!/usr/bin/env bash
set -euo pipefail

ROOT=/essfs10/daishibo/workspaces/geopt-dynamic-cfd-16wind-production
OUT=/essfs10/daishibo/data/geopt_dynamic_cfd_runs/h1_16wind_partial_5traj_v1
PY=/Node10_nvme/iat2/miniconda3/envs/sam3d-objects/bin/python
MANIFEST=$OUT/cache_n70000/manifest.json
HASHES=$ROOT/configs/h1_16wind_partial_5traj_v1.sha256
STATUS=$OUT/phase1_status.txt
CACHE=$OUT/cache_n70000

mkdir -p "$OUT/logs" "$OUT/smoke" "$OUT/phase1_70k_3000e_seed17"
printf 'waiting_for_gpu %s\n' "$(date -u +%FT%TZ)" > "$STATUS"

until nvidia-smi --query-gpu=index --format=csv,noheader >/dev/null 2>&1; do
  sleep 60
done

printf 'verifying_source_hdf5_hashes %s\n' "$(date -u +%FT%TZ)" > "$STATUS"
sha256sum --check "$HASHES" > "$OUT/hash_audit.log" 2>&1
printf 'verifying_training_cache %s\n' "$(date -u +%FT%TZ)" > "$STATUS"
"$PY" - <<PY > "$OUT/cache_manifest_audit.log"
import sys
sys.path.insert(0, "$ROOT")
from data_provider.dynamic_cfd import load_trajectory_manifest
manifest = load_trajectory_manifest("$MANIFEST", require_production_eligible=True, require_hashes=True, verify_hashes=True)
assert len(manifest.records) == 5
print([(record.trajectory_id, record.split) for record in manifest.records])
PY
printf 'materializing_70k_cache %s\n' "$(date -u +%FT%TZ)" > "$STATUS"
"$PY" "$ROOT/scripts/materialize_h1_16wind_cache.py" \
  --manifest "$MANIFEST" --output-dir "$CACHE" --points 70000 \
  > "$OUT/logs/materialize_70k_cache.log" 2>&1
MANIFEST=$CACHE/manifest.json
printf 'running_70k_smoke %s\n' "$(date -u +%FT%TZ)" > "$STATUS"
CUDA_VISIBLE_DEVICES=1 "$PY" "$ROOT/scripts/smoke_h1_16wind_models.py" \
  --manifest "$MANIFEST" --output "$OUT/smoke/70k_four_models_gpu.json" --points 70000 \
  > "$OUT/logs/70k_smoke.log" 2>&1

test -s "$OUT/smoke/70k_four_models_gpu.json"
printf 'launching_seed17_models %s\n' "$(date -u +%FT%TZ)" > "$STATUS"

run_model() {
  local gpu=$1
  local label=$2
  local name=$3
  local init=$4
  if [[ -f "$OUT/phase1_70k_3000e_seed17/$label/run_manifest.json" ]]; then
    printf 'skipping_existing_%s %s\n' "$label" "$(date -u +%FT%TZ)" >> "$STATUS"
    return 0
  fi
  local extra=()
  if [[ "$init" == geopt_pretrained ]]; then
    extra=(--pretrained-checkpoint /essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt)
  fi
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$ROOT/scripts/train_dynamic_cfd_v0.py" \
    --manifest "$MANIFEST" --output-dir "$OUT/phase1_70k_3000e_seed17/$label" \
    --model "$name" --initialization "$init" --points 70000 --epochs 3000 \
    --min-epochs 1500 --early-stop-patience 500 --early-stop-smoothing 5 \
    --early-stop-min-relative-improvement 0.0025 --validation-every 25 \
    --validation-rollout-steps 100 --steps-per-epoch 12 --seed 17 --subset-seed 20260803 --u-ref 8 --l-ref 1 \
    --device cuda --allow-unhashed-data "${extra[@]}" \
    > "$OUT/logs/${label}_seed17.log" 2>&1
}

run_model 1 dynamic_geopt dynamic_transolver geopt_pretrained &
run_model 3 dynamic_scratch dynamic_transolver from_scratch &
wait
printf 'dynamic_transolver_seed17_complete %s\n' "$(date -u +%FT%TZ)" > "$STATUS"

# GPUs 0,2,4--7 are occupied by the ongoing CFD pipeline. Reuse the two idle
# GPUs after the paired DynamicTransolver runs complete instead of co-scheduling
# graph training with pimpleFoam.
run_model 1 mgn_knn mgn_knn from_scratch &
run_model 3 sdf_gns sdf_gns from_scratch &
wait
printf 'seed17_complete %s\n' "$(date -u +%FT%TZ)" > "$STATUS"
