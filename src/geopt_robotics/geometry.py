from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from .config import resolve_run_path, sha256


def _mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def diagnose_geometry(config: dict, export_glb: bool = True) -> dict:
    source = Path(config["geometry"]["source"])
    output = resolve_run_path(config, config["geometry"]["production_surface"])
    report_path = Path(config["run_root"]) / "geometry_diagnostics.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    mesh = _mesh(source)
    components = sorted(mesh.split(only_watertight=False), key=lambda item: len(item.faces), reverse=True)
    if not components:
        raise RuntimeError(f"No components found in {source}")
    main = components[0]
    expected = int(config["geometry"]["expected_main_faces"])
    if len(main.faces) != expected:
        raise RuntimeError(f"Main component has {len(main.faces)} faces; expected {expected}")

    total_area = float(sum(component.area for component in components))
    fragment_fraction = float(sum(component.area for component in components[1:]) / total_area)
    limit = float(config["geometry"]["max_fragment_area_fraction"])
    if fragment_fraction > limit:
        raise RuntimeError(f"Fragment area fraction {fragment_fraction:.3g} exceeds {limit:.3g}")

    main.export(output)
    if export_glb:
        main.export(output.with_suffix(".glb"))
    rows = []
    for index, component in enumerate(components):
        rows.append({
            "index": index,
            "vertices": int(len(component.vertices)),
            "faces": int(len(component.faces)),
            "watertight": bool(component.is_watertight),
            "area_m2": float(component.area),
            "volume_m3": float(component.volume),
            "bounds_m": np.asarray(component.bounds).tolist(),
            "centroid_m": np.asarray(component.centroid).tolist(),
        })
    report = {
        "source": str(source),
        "source_sha256": sha256(source),
        "production_surface": str(output),
        "production_sha256": sha256(output),
        "component_count": len(components),
        "fragment_area_fraction": fragment_fraction,
        "components": rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

