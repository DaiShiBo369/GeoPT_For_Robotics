from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .config import resolve_run_path, sha256
from .winds import Wind, configured_winds


def foam_header(obj: str, cls: str = "dictionary") -> str:
    return f"""FoamFile
{{
    version 2.0;
    format ascii;
    class {cls};
    object {obj};
}}
"""


def _vec(values) -> str:
    return "(" + " ".join(f"{float(value):.9g}" for value in values) + ")"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _hardlink_or_copy(source: str, destination: str) -> str:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def prepare_shared_mesh(config: dict) -> Path:
    hifi = config.get("steady_hifi")
    if hifi:
        level = hifi["production_mesh_level"]
        reference = Path(config["run_root"]) / "meshes" / level
        quality_path = reference / "mesh_quality.json"
        if not quality_path.exists() or not json.loads(quality_path.read_text(encoding="utf-8")).get("accepted"):
            raise RuntimeError(f"Build and validate the {level} mesh first: {reference}")
        if hifi.get("require_grid_acceptance", True):
            study = Path(config["run_root"]) / "grid_study/summary.json"
            if not study.exists() or not json.loads(study.read_text(encoding="utf-8")).get("accepted"):
                raise RuntimeError("Grid study must pass before production cases are prepared")
    else:
        reference = Path(config["openfoam"]["reference_case"])
    production = resolve_run_path(config, config["geometry"]["production_surface"])
    if not production.exists():
        raise FileNotFoundError(f"Run diagnose-geometry first: {production}")
    mesh_root = Path(config["run_root"]) / "shared_mesh"
    poly_mesh = mesh_root / "constant/polyMesh"
    if not poly_mesh.exists():
        poly_mesh.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(reference / "constant/polyMesh", poly_mesh, copy_function=_hardlink_or_copy)
    if (reference / "system/checkMeshDict").exists():
        (mesh_root / "system").mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference / "system/checkMeshDict", mesh_root / "system/checkMeshDict")
    metadata = {
        "source_surface": str(production),
        "source_surface_sha256": sha256(production),
        "reference_case": str(reference),
        "reference_mesh": str(reference / "constant/polyMesh"),
        "reuse_mode": "hardlink_or_copy",
    }
    _write(mesh_root / "mesh_provenance.json", json.dumps(metadata, indent=2))
    return mesh_root


def _farfield_names(config: dict) -> list[str]:
    if not config.get("steady_hifi"):
        return ["inlet", "outlet", "sides"]
    names = ["x_min", "x_max", "y_min", "y_max", "z_max"]
    if not config["steady_hifi"]["ground"]["enabled"]:
        names.append("z_min")
    return names


def _scalar_field(config: dict, name: str, dimensions: str, value: float, wall_type: str) -> str:
    outer = "\n".join(
        f"    {patch} {{ type inletOutlet; inletValue uniform {value:.9g}; value uniform {value:.9g}; }}"
        for patch in _farfield_names(config)
    )
    ground = ""
    if config.get("steady_hifi", {}).get("ground", {}).get("enabled"):
        ground = f"\n    ground {{ type {wall_type}; value uniform {value:.9g}; }}"
    return foam_header(name, "volScalarField") + f"""
dimensions {dimensions};
internalField uniform {value:.9g};
boundaryField
{{
{outer}{ground}
    robot {{ type {wall_type}; value uniform {value:.9g}; }}
}}
"""


def _write_case_files(case: Path, config: dict, wind: Wind) -> None:
    foam = config["openfoam"]
    velocity = _vec(wind.vector)
    intensity = float(foam["turbulence_intensity"])
    length_scale = float(foam["turbulence_length_scale_m"])
    k_value = 1.5 * (wind.speed * intensity) ** 2
    omega_value = math.sqrt(k_value) / (0.09 ** 0.25 * length_scale)

    if config.get("steady_hifi"):
        outer_u = "\n".join(
            f"    {patch} {{ type freestream; freestreamValue uniform {velocity}; value uniform {velocity}; }}"
            for patch in _farfield_names(config)
        )
        outer_p = "\n".join(
            f"    {patch} {{ type freestreamPressure; value uniform 0; }}"
            for patch in _farfield_names(config)
        )
        ground_u = ""
        ground_p = ""
        if config["steady_hifi"]["ground"]["enabled"]:
            ground_velocity = _vec(config["steady_hifi"]["ground"]["velocity_m_s"])
            ground_u = f"\n    ground {{ type movingWallVelocity; value uniform {ground_velocity}; }}"
            ground_p = "\n    ground { type zeroGradient; }"
    else:
        outer_u = "\n".join(
            f"    {patch} {{ type inletOutlet; inletValue uniform {velocity}; value uniform {velocity}; }}"
            for patch in _farfield_names(config)
        )
        outer_p = "\n".join(
            f"    {patch} {{ type fixedValue; value uniform 0; }}" for patch in _farfield_names(config)
        )
        ground_u = ground_p = ""

    _write(case / "0/U", foam_header("U", "volVectorField") + f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform {velocity};
boundaryField
{{
{outer_u}{ground_u}
    robot {{ type noSlip; }}
}}
""")
    _write(case / "0/p", foam_header("p", "volScalarField") + f"""
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{{
{outer_p}{ground_p}
    robot {{ type zeroGradient; }}
}}
""")
    _write(case / "0/k", _scalar_field(config, "k", "[0 2 -2 0 0 0 0]", k_value, "kqRWallFunction"))
    _write(case / "0/omega", _scalar_field(config, "omega", "[0 0 -1 0 0 0 0]", omega_value, "omegaWallFunction"))
    outer_nut = "\n".join(
        f"    {patch} {{ type calculated; value uniform 0; }}" for patch in _farfield_names(config)
    )
    ground_nut = ""
    if config.get("steady_hifi", {}).get("ground", {}).get("enabled"):
        ground_nut = "\n    ground { type nutkWallFunction; value uniform 0; }"
    _write(case / "0/nut", foam_header("nut", "volScalarField") + f"""
dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{{
{outer_nut}{ground_nut}
    robot {{ type nutkWallFunction; value uniform 0; }}
}}
""")
    _write(case / "constant/transportProperties", foam_header("transportProperties") + f"""
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {float(foam['nu_m2_s']):.9g};
""")
    _write(case / "constant/turbulenceProperties", foam_header("turbulenceProperties") + """
simulationType RAS;
RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }
""")
    _write(case / "system/fvSchemes", foam_header("fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwindV grad(U);
    turbulence bounded Gauss upwind;
    div(phi,k) $turbulence;
    div(phi,omega) $turbulence;
    div(div(phi,U)) Gauss linear;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""")
    _write(case / "system/fvSolution", foam_header("fvSolution") + """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.02; }
    Phi { $p; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
}
potentialFlow { nNonOrthogonalCorrectors 10; }
relaxationFactors
{
    fields { p 0.2; }
    equations { U 0.5; k 0.5; omega 0.5; }
}
""")
    _write(case / "system/decomposeParDict", foam_header("decomposeParDict") + f"""
numberOfSubdomains {int(foam['ranks'])};
method scotch;
""")
    _write_control(case, config, int(foam["min_iterations"]))


def _write_control(case: Path, config: dict, end_time: int) -> None:
    rho = float(config["openfoam"]["density_kg_m3"])
    diagnostics = ""
    if config.get("steady_hifi"):
        fluxes = "\n".join(f"""
    flux_{patch}
    {{
        type surfaceFieldValue;
        libs ("libfieldFunctionObjects.so");
        regionType patch;
        name {patch};
        operation sum;
        fields (phi);
        writeControl timeStep;
        writeInterval 10;
    }}""" for patch in _farfield_names(config))
        diagnostics = f"""
    yPlus
    {{
        type yPlus;
        libs ("libfieldFunctionObjects.so");
        writeControl timeStep;
        writeInterval 50;
    }}
    wallShearStress
    {{
        type wallShearStress;
        libs ("libfieldFunctionObjects.so");
        patches (robot);
        writeControl timeStep;
        writeInterval 50;
    }}
{fluxes}
"""
    _write(case / "system/controlDict", foam_header("controlDict") + f"""
application simpleFoam;
startFrom latestTime;
stopAt endTime;
endTime {end_time};
deltaT 1;
writeControl timeStep;
writeInterval 250;
purgeWrite 2;
writeFormat binary;
writePrecision 8;
writeCompression off;
runTimeModifiable true;
functions
{{
    forces
    {{
        type forces;
        libs ("libforces.so");
        patches (robot);
        rho rhoInf;
        rhoInf {rho:.9g};
        CofR (0 0 0);
        writeControl timeStep;
        writeInterval 1;
    }}
{diagnostics}
}}
""")


def prepare_cases(config: dict) -> list[Path]:
    mesh_root = prepare_shared_mesh(config)
    cases_root = Path(config["run_root"]) / "cases"
    cases_root.mkdir(parents=True, exist_ok=True)
    result = []
    for wind in configured_winds(config):
        case = cases_root / wind.case_id
        for relative in ("0", "constant", "system", "logs"):
            (case / relative).mkdir(parents=True, exist_ok=True)
        mesh_link = case / "constant/polyMesh"
        if not mesh_link.exists():
            mesh_link.symlink_to(mesh_root / "constant/polyMesh", target_is_directory=True)
        _write_case_files(case, config, wind)
        metadata = {"case_id": wind.case_id, "split": wind.split, "speed_m_s": wind.speed,
                    "yaw_deg": wind.yaw_deg, "velocity_m_s": wind.vector}
        _write(case / "case_metadata.json", json.dumps(metadata, indent=2))
        result.append(case)
    return result


def prepare_pilot_case(config: dict) -> Path:
    if not config.get("steady_hifi"):
        raise ValueError("run-pilot requires a steady_hifi configuration")
    level = config["steady_hifi"]["production_mesh_level"]
    mesh = Path(config["run_root"]) / "meshes" / level
    quality = mesh / "mesh_quality.json"
    if not quality.exists() or not json.loads(quality.read_text(encoding="utf-8")).get("accepted"):
        raise RuntimeError(f"Build the {level} mesh before running the pilot")
    case = Path(config["run_root"]) / "cases/pilot_u3_yaw_p0"
    for relative in ("0", "constant", "system", "logs"):
        (case / relative).mkdir(parents=True, exist_ok=True)
    mesh_link = case / "constant/polyMesh"
    if not mesh_link.exists():
        mesh_link.symlink_to(mesh / "constant/polyMesh", target_is_directory=True)
    wind = Wind("pilot", 3.0, 0.0)
    _write_case_files(case, config, wind)
    _write(case / "case_metadata.json", json.dumps(
        {"case_id": case.name, "split": "pilot", "speed_m_s": 3.0,
         "yaw_deg": 0.0, "velocity_m_s": wind.vector}, indent=2))
    return case


def _run(case: Path, config: dict, command: str, log_name: str, append: bool = False) -> int:
    bashrc = Path(config["openfoam"]["root"]) / "etc/bashrc"
    mode = "a" if append else "w"
    with (case / "logs" / log_name).open(mode, encoding="utf-8") as stream:
        process = subprocess.run(
            ["bash", "-lc", f"source {bashrc} >/dev/null 2>&1 && {command} -case {case}"],
            cwd=case,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return process.returncode


_RESIDUAL = re.compile(r"Solving for (Ux|Uy|Uz|p|k|omega), Initial residual = ([0-9.eE+-]+)")
_GLOBAL_CONTINUITY = re.compile(r"global = ([0-9.eE+-]+)")
_TOTAL_FORCE = re.compile(r"Total\s+: \(([0-9.eE+\-]+) ([0-9.eE+\-]+) ([0-9.eE+\-]+)\)")


def convergence_status(log_path: Path, config: dict) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    residual_rows = [(name, float(value)) for name, value in _RESIDUAL.findall(text)]
    recent_residuals: dict[str, list[float]] = {}
    for name, value in residual_rows:
        recent_residuals.setdefault(name, []).append(value)
    # Each iteration writes force Total followed by moment Total. Keep force rows only.
    total_rows = _TOTAL_FORCE.findall(text)
    forces = np.asarray([[float(value) for value in row] for row in total_rows[::2]], dtype=float)
    continuity = [abs(float(value)) for value in _GLOBAL_CONTINUITY.findall(text)]
    force_cv = math.inf
    window = int(config.get("steady_hifi", {}).get("convergence", {}).get("force_window", 100))
    force_slope = math.inf
    if len(forces) >= window:
        drag = forces[-window:, 0]
        force_cv = float(np.std(drag) / max(abs(np.mean(drag)), 1e-12))
        half = window // 2
        force_slope = float(abs(np.mean(drag[-half:]) - np.mean(drag[:half]))
                            / max(abs(np.mean(drag)), 1e-12))
    stable_residuals = True
    final_residuals = {}
    for name, values in recent_residuals.items():
        final_residuals[name] = values[-1]
        if len(values) >= 100:
            previous = np.median(values[-100:-50])
            recent = np.median(values[-50:])
            stable_residuals &= bool(np.isfinite(recent) and recent <= 1.05 * max(previous, 1e-30))
    latest_time = max((int(value) for value in re.findall(r"^Time = (\d+)$", text, re.MULTILINE)), default=0)
    accepted = (
        latest_time >= int(config["openfoam"]["min_iterations"])
        and force_cv < float(config["openfoam"]["force_cv_limit"])
        and continuity
        and continuity[-1] < float(config["openfoam"]["continuity_limit"])
        and stable_residuals
        and "End" in text
    )
    if config.get("steady_hifi"):
        accepted &= force_slope < float(config["steady_hifi"]["convergence"]["force_slope_limit"])
    return {"accepted": bool(accepted), "latest_time": latest_time,
            f"force_cv_{window}": force_cv, "force_relative_drift": force_slope,
            "global_continuity": continuity[-1] if continuity else None,
            "stable_residuals": stable_residuals, "final_initial_residuals": final_residuals}


def run_case(config: dict, case_id: str, cleanup: bool = True) -> dict:
    case = Path(config["run_root"]) / "cases" / case_id
    if not case.exists():
        raise FileNotFoundError(f"Case not prepared: {case}")
    ranks = int(config["openfoam"]["ranks"])
    log = case / "logs/simpleFoam.log"
    potential_marker = case / "logs/potentialFoam.complete"
    if not potential_marker.exists():
        if _run(case, config, "decomposePar -force", "decomposePar.log"):
            raise RuntimeError(f"decomposePar failed for {case_id}")
        if _run(case, config, f"mpirun -np {ranks} potentialFoam -parallel -initialiseUBCs -writephi -writep", "potentialFoam.log"):
            raise RuntimeError(f"potentialFoam failed for {case_id}")
        potential_marker.write_text("ok\n", encoding="utf-8")
    status = convergence_status(log, config)
    for end_time in range(int(config["openfoam"]["min_iterations"]),
                          int(config["openfoam"]["max_iterations"]) + 1,
                          int(config["openfoam"]["chunk_iterations"])):
        if status["accepted"]:
            break
        if status["latest_time"] >= end_time:
            continue
        _write_control(case, config, end_time)
        returncode = _run(case, config, f"mpirun -np {ranks} simpleFoam -parallel", "simpleFoam.log", append=True)
        if returncode:
            raise RuntimeError(f"simpleFoam failed for {case_id}; see {log}")
        status = convergence_status(log, config)
        if status["accepted"]:
            break
    if not status["accepted"]:
        status["quarantined"] = True
    else:
        processors = list(case.glob("processor*"))
        if processors:
            if _run(case, config, "reconstructPar -latestTime", "reconstructPar.log"):
                raise RuntimeError(f"reconstructPar failed for {case_id}")
            if cleanup:
                for processor in processors:
                    shutil.rmtree(processor)
    _write(case / "convergence.json", json.dumps(status, indent=2))
    return status


def _run_case_worker(config: dict, case_id: str) -> tuple[str, dict]:
    try:
        return case_id, run_case(config, case_id)
    except Exception as error:
        return case_id, {"accepted": False, "error": f"{type(error).__name__}: {error}"}


def run_case_matrix(config: dict, workers: int = 1) -> dict[str, dict]:
    case_ids = [wind.case_id for wind in configured_winds(config)]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_run_case_worker, config, case_id): case_id for case_id in case_ids}
        for future in as_completed(futures):
            case_id, status = future.result()
            results[case_id] = status
            summary = Path(config["run_root"]) / "cfd_matrix_status.json"
            summary.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
