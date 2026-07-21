from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .config import resolve_run_path


MESH_LEVELS = {
    "coarse": {"background": (56, 36, 40), "surface": (5, 6), "near": 3, "wake": 2,
               "max_cells": 12_000_000},
    "medium": {"background": (72, 44, 64), "surface": (6, 7), "near": 4, "wake": 3,
               "max_cells": 30_000_000},
    "fine": {"background": (88, 56, 76), "surface": (7, 8), "near": 5, "wake": 4,
             "max_cells": 60_000_000},
}


def _header(obj: str) -> str:
    return f"""FoamFile
{{
    version 2.0;
    format ascii;
    class dictionary;
    object {obj};
}}
"""


def _vec(values) -> str:
    return "(" + " ".join(f"{float(value):.9g}" for value in values) + ")"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def first_layer_thickness(config: dict, speed: float | None = None) -> float:
    """Estimate full first-cell height; its centre is the y+ sampling location."""
    foam = config["openfoam"]
    hifi = config["steady_hifi"]
    speed = float(speed or hifi["layers"]["design_speed_m_s"])
    length = float(hifi["reference_length_m"])
    nu = float(foam["nu_m2_s"])
    reynolds = max(speed * length / nu, 1.0)
    skin_friction = 0.026 / reynolds ** (1.0 / 7.0)
    friction_velocity = speed * math.sqrt(0.5 * skin_friction)
    centre_height = float(hifi["layers"]["target_y_plus"]) * nu / friction_velocity
    return 2.0 * centre_height


def layer_total_thickness(first: float, count: int, expansion: float) -> float:
    return first * (expansion ** count - 1.0) / (expansion - 1.0)


def _load_surface(config: dict) -> tuple[Path, np.ndarray, np.ndarray]:
    surface = resolve_run_path(config, config["geometry"]["production_surface"])
    if not surface.exists():
        raise FileNotFoundError(f"Run diagnose-geometry first: {surface}")
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    with surface.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                point = np.fromstring(line[2:], sep=" ", count=3)
                if len(point) == 3:
                    lower = np.minimum(lower, point)
                    upper = np.maximum(upper, point)
    if not np.isfinite(lower).all():
        raise ValueError(f"No OBJ vertices found: {surface}")
    return surface, lower, upper


def domain_geometry(config: dict) -> dict:
    _, bmin, bmax = _load_surface(config)
    hifi = config["steady_hifi"]
    length = float(hifi["reference_length_m"])
    centre = 0.5 * (bmin + bmax)
    domain = hifi["domain"]
    dmin = np.array([
        bmin[0] - float(domain["downstream_lengths"]) * length,
        centre[1] - float(domain["lateral_lengths"]) * length,
        centre[2] - float(domain["vertical_lengths"]) * length,
    ])
    dmax = np.array([
        bmax[0] + float(domain["upstream_lengths"]) * length,
        centre[1] + float(domain["lateral_lengths"]) * length,
        centre[2] + float(domain["vertical_lengths"]) * length,
    ])
    location = np.array([dmax[0] - 0.1 * (dmax[0] - dmin[0]), centre[1], centre[2]])
    return {"object_min": bmin, "object_max": bmax, "domain_min": dmin,
            "domain_max": dmax, "location_in_mesh": location}


def _block_mesh_dict(config: dict, level: str, domain: dict) -> str:
    mn, mx = domain["domain_min"], domain["domain_max"]
    nx, ny, nz = MESH_LEVELS[level]["background"]
    points = [(mn[0], mn[1], mn[2]), (mx[0], mn[1], mn[2]),
              (mx[0], mx[1], mn[2]), (mn[0], mx[1], mn[2]),
              (mn[0], mn[1], mx[2]), (mx[0], mn[1], mx[2]),
              (mx[0], mx[1], mx[2]), (mn[0], mx[1], mx[2])]
    vertices = "\n".join(f"    {_vec(point)}" for point in points)
    ground = bool(config["steady_hifi"]["ground"]["enabled"])
    zmin_name = "ground" if ground else "z_min"
    return _header("blockMeshDict") + f"""
convertToMeters 1;
vertices
(
{vertices}
);
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1));
edges ();
boundary
(
    x_min {{ type patch; faces ((0 4 7 3)); }}
    x_max {{ type patch; faces ((1 2 6 5)); }}
    y_min {{ type patch; faces ((0 1 5 4)); }}
    y_max {{ type patch; faces ((3 7 6 2)); }}
    {zmin_name} {{ type {'wall' if ground else 'patch'}; faces ((0 3 2 1)); }}
    z_max {{ type patch; faces ((4 5 6 7)); }}
);
mergePatchPairs ();
"""


def _snappy_dict(config: dict, level: str, domain: dict) -> str:
    profile = MESH_LEVELS[level]
    hifi = config["steady_hifi"]
    length = float(hifi["reference_length_m"])
    omin, omax = domain["object_min"], domain["object_max"]
    first = first_layer_thickness(config)
    count = int(hifi["layers"]["count"])
    expansion = float(hifi["layers"]["expansion_ratio"])
    near_min = omin - np.array([0.5, 0.75, 0.75]) * length
    near_max = omax + np.array([0.75, 0.75, 0.75]) * length
    wake_min = np.array([omin[0] - 4.0 * length, omin[1] - length, omin[2] - length])
    wake_max = np.array([omax[0] + 0.5 * length, omax[1] + length, omax[2] + length])
    return _header("snappyHexMeshDict") + f"""
castellatedMesh true;
snap true;
addLayers true;
geometry
{{
    robot.obj {{ type triSurfaceMesh; name robot; }}
    nearBody {{ type searchableBox; min {_vec(near_min)}; max {_vec(near_max)}; }}
    wake {{ type searchableBox; min {_vec(wake_min)}; max {_vec(wake_max)}; }}
}}
castellatedMeshControls
{{
    maxLocalCells {profile['max_cells']};
    maxGlobalCells {profile['max_cells']};
    minRefinementCells 10;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 3;
    features ({{ file "robot.eMesh"; level {profile['surface'][0]}; }});
    refinementSurfaces
    {{
        robot
        {{
            level ({profile['surface'][0]} {profile['surface'][1]});
            patchInfo {{ type wall; }}
        }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
        nearBody {{ mode inside; levels ((1e15 {profile['near']})); }}
        wake {{ mode inside; levels ((1e15 {profile['wake']})); }}
    }}
    locationInMesh {_vec(domain['location_in_mesh'])};
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 5; tolerance 2.0; nSolveIter 80; nRelaxIter 8;
    nFeatureSnapIter 20; implicitFeatureSnap false; explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}
addLayersControls
{{
    relativeSizes false;
    layers {{ "robot.*" {{ nSurfaceLayers {count}; }} }}
    expansionRatio {expansion:.9g};
    firstLayerThickness {first:.9g};
    minThickness {0.25 * first:.9g};
    nGrow 1; featureAngle 50; slipFeatureAngle 30; nRelaxIter 8;
    nSmoothSurfaceNormals 3; nSmoothNormals 5; nSmoothThickness 15;
    maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90; nBufferCellsNoExtrude 1; nLayerIter 80;
}}
meshQualityControls
{{
    maxNonOrtho 70; maxBoundarySkewness 4; maxInternalSkewness 4;
    maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1;
    minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.02;
    minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
}}
debug 0;
mergeTolerance 1e-6;
"""


def prepare_mesh(config: dict, level: str) -> Path:
    if level not in MESH_LEVELS:
        raise ValueError(f"Unknown mesh level: {level}")
    surface, _, _ = _load_surface(config)
    root = Path(config["run_root"]) / "meshes" / level
    (root / "constant/triSurface").mkdir(parents=True, exist_ok=True)
    (root / "system").mkdir(parents=True, exist_ok=True)
    target = root / "constant/triSurface/robot.obj"
    if not target.exists():
        try:
            target.hardlink_to(surface)
        except OSError:
            shutil.copy2(surface, target)
    domain = domain_geometry(config)
    _write(root / "system/blockMeshDict", _block_mesh_dict(config, level, domain))
    _write(root / "system/surfaceFeatureExtractDict", _header("surfaceFeatureExtractDict") + """
robot.obj
{
    extractionMethod extractFromSurface;
    includedAngle 150;
    subsetFeatures { nonManifoldEdges no; openEdges yes; }
    writeObj yes;
}
""")
    _write(root / "system/snappyHexMeshDict", _snappy_dict(config, level, domain))
    _write(root / "system/decomposeParDict", _header("decomposeParDict") + f"""
numberOfSubdomains {int(config['openfoam']['ranks'])};
method scotch;
""")
    _write(root / "system/controlDict", _header("controlDict") + """
application snappyHexMesh;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime 1;
deltaT 1;
writeControl timeStep;
writeInterval 1;
writeFormat binary;
runTimeModifiable false;
""")
    _write(root / "system/fvSchemes", _header("fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    _write(root / "system/fvSolution", _header("fvSolution") + """
solvers {}
""")
    metadata = {"level": level, "profile": MESH_LEVELS[level],
                "first_layer_thickness_m": first_layer_thickness(config),
                "domain": {key: value.tolist() for key, value in domain.items()}}
    _write(root / "mesh_plan.json", json.dumps(metadata, indent=2))
    return root


def _foam_run(config: dict, case: Path, command: str, log_name: str) -> None:
    bashrc = Path(config["openfoam"]["root"]) / "etc/bashrc"
    with (case / log_name).open("w", encoding="utf-8") as stream:
        result = subprocess.run(["bash", "-lc", f"source {bashrc} >/dev/null 2>&1 && {command} -case {case}"],
                                cwd=case, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{command} failed; see {case / log_name}")


def build_mesh(config: dict, level: str, prepare_only: bool = False) -> dict:
    root = prepare_mesh(config, level)
    if prepare_only:
        return json.loads((root / "mesh_plan.json").read_text(encoding="utf-8"))
    ranks = int(config["openfoam"]["ranks"])
    _foam_run(config, root, "blockMesh", "log.blockMesh")
    _foam_run(config, root, "surfaceFeatureExtract", "log.surfaceFeatureExtract")
    _foam_run(config, root, "decomposePar -force", "log.decomposePar")
    _foam_run(config, root, f"mpirun -np {ranks} snappyHexMesh -parallel -overwrite", "log.snappyHexMesh")
    _foam_run(config, root, "reconstructParMesh -constant", "log.reconstructParMesh")
    _foam_run(config, root, "checkMesh -allGeometry -allTopology", "log.checkMesh")
    for processor in root.glob("processor*"):
        shutil.rmtree(processor)
    quality = mesh_quality(root / "log.checkMesh")
    _write(root / "mesh_quality.json", json.dumps(quality, indent=2))
    if not quality["accepted"]:
        raise RuntimeError(f"Mesh {level} failed quality gates: {quality}")
    return quality


def mesh_quality(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    cells = re.search(r"cells:\s+(\d+)", text)
    non_ortho = re.search(r"Max non-orthogonality = ([0-9.eE+-]+)", text)
    skew = re.search(r"Max skewness = ([0-9.eE+-]+)", text)
    result = {"cells": int(cells.group(1)) if cells else None,
              "max_non_orthogonality": float(non_ortho.group(1)) if non_ortho else None,
              "max_skewness": float(skew.group(1)) if skew else None,
              "mesh_ok": "Mesh OK" in text}
    result["accepted"] = bool(result["mesh_ok"] and result["max_non_orthogonality"] is not None
                              and result["max_non_orthogonality"] <= 70
                              and result["max_skewness"] is not None and result["max_skewness"] <= 4)
    return result


def grid_study(config: dict) -> dict:
    root = Path(config["run_root"]) / "grid_study"
    rows = {}
    for level in MESH_LEVELS:
        path = root / f"{level}.json"
        if path.exists():
            rows[level] = json.loads(path.read_text(encoding="utf-8"))
    if not all(level in rows for level in MESH_LEVELS):
        raise RuntimeError(f"Grid metrics required at {root}/{{coarse,medium,fine}}.json")
    limits = config["steady_hifi"]["grid_acceptance"]
    comparisons = {}
    for left, right in (("coarse", "medium"), ("medium", "fine")):
        a, b = rows[left], rows[right]
        comparisons[f"{left}_to_{right}"] = {
            "drag_relative_difference": abs(a["drag_n"] - b["drag_n"]) / max(abs(b["drag_n"]), 1e-12),
            "pressure_relative_l2": float(a["pressure_relative_l2_to_fine"]),
            "wake_velocity_relative_l2": float(a["wake_velocity_relative_l2_to_fine"]),
        }
    final = comparisons["medium_to_fine"]
    accepted = (final["drag_relative_difference"] < float(limits["drag_relative"])
                and final["pressure_relative_l2"] < float(limits["pressure_relative_l2"])
                and final["wake_velocity_relative_l2"] < float(limits["wake_velocity_relative_l2"]))
    result = {"accepted": bool(accepted), "production_level": "medium" if accepted else None,
              "cases": rows, "comparisons": comparisons}
    _write(root / "summary.json", json.dumps(result, indent=2))
    return result


def _last_flux(case: Path, patch: str) -> float | None:
    files = sorted((case / f"postProcessing/flux_{patch}").glob("*/surfaceFieldValue.dat"))
    if not files:
        return None
    rows = []
    for line in files[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            rows.append(line.split())
    return float(rows[-1][-1]) if rows else None


def validate_cfd_case(config: dict, case_id: str) -> dict:
    from .openfoam import _farfield_names, convergence_status

    case = Path(config["run_root"]) / "cases" / case_id
    convergence = convergence_status(case / "logs/simpleFoam.log", config)
    text = (case / "logs/simpleFoam.log").read_text(encoding="utf-8", errors="replace")
    y_rows = re.findall(
        r"patch robot y\+\s*:\s*min\s*=\s*([0-9.eE+-]+),\s*max\s*=\s*([0-9.eE+-]+),\s*average\s*=\s*([0-9.eE+-]+)",
        text,
    )
    y_plus = ({"min": float(y_rows[-1][0]), "max": float(y_rows[-1][1]),
               "average": float(y_rows[-1][2])} if y_rows else None)
    fluxes = {patch: _last_flux(case, patch) for patch in _farfield_names(config)}
    available = [value for value in fluxes.values() if value is not None]
    throughput = max(sum(value for value in available if value > 0),
                     abs(sum(value for value in available if value < 0)), 1e-30)
    imbalance = abs(sum(available)) / throughput if available else math.inf
    limits = config["steady_hifi"]["cfd_acceptance"]
    y_ok = bool(y_plus and y_plus["average"] <= float(limits["mean_y_plus_max"])
                and y_plus["max"] <= float(limits["max_y_plus_max"]))
    accepted = bool(convergence["accepted"] and imbalance < float(limits["mass_imbalance_relative"])
                    and y_ok)
    result = {"accepted": accepted, "convergence": convergence, "y_plus": y_plus,
              "boundary_fluxes_m3_s": fluxes, "mass_imbalance_relative": imbalance}
    _write(case / "cfd_quality.json", json.dumps(result, indent=2))
    return result


def corrected_first_layer_thickness(config: dict, observed_mean_y_plus: float) -> float:
    if observed_mean_y_plus <= 0:
        raise ValueError("Observed mean y+ must be positive")
    target = float(config["steady_hifi"]["layers"]["target_y_plus"])
    return first_layer_thickness(config) * target / observed_mean_y_plus


def quality_report(config: dict) -> Path:
    root = Path(config["run_root"])
    mesh_rows = {}
    for level in MESH_LEVELS:
        path = root / f"meshes/{level}/mesh_quality.json"
        if path.exists():
            mesh_rows[level] = json.loads(path.read_text(encoding="utf-8"))
    grid_path = root / "grid_study/summary.json"
    grid = json.loads(grid_path.read_text(encoding="utf-8")) if grid_path.exists() else None
    case_rows = {}
    for path in sorted((root / "cases").glob("*/cfd_quality.json")):
        case_rows[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    lines = ["# H1 静态稳态 CFD 质量报告", "", "## 当前状态", "",
             f"- 已通过网格质量检查：{sum(bool(row.get('accepted')) for row in mesh_rows.values())}/3",
             f"- 网格无关性：{'通过' if grid and grid.get('accepted') else '未通过或尚未执行'}",
             f"- 已通过 CFD 质量门控：{sum(bool(row.get('accepted')) for row in case_rows.values())}/{len(case_rows)}",
             "", "## 网格", "", "| 层级 | 单元数 | 最大非正交度 | 最大 skewness | 通过 |",
             "|---|---:|---:|---:|---|" ]
    for level in MESH_LEVELS:
        row = mesh_rows.get(level, {})
        lines.append(f"| {level} | {row.get('cells', '-')} | {row.get('max_non_orthogonality', '-')} | "
                     f"{row.get('max_skewness', '-')} | {'是' if row.get('accepted') else '否'} |")
    lines.extend(["", "## 算例", "", "| 工况 | 质量不平衡 | 平均 y+ | 通过 |",
                  "|---|---:|---:|---|"])
    for case_id, row in case_rows.items():
        y_plus = row.get("y_plus") or {}
        lines.append(f"| {case_id} | {row.get('mass_imbalance_relative', '-')} | "
                     f"{y_plus.get('average', '-')} | {'是' if row.get('accepted') else '否'} |")
    output = root / "CFD_QUALITY_REPORT_ZH.md"
    _write(output, "\n".join(lines) + "\n")
    return output
