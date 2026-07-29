from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from geopt_robotics.dataset import normalize_geometry, surface_features, volume_features
from geopt_robotics.openfoam import convergence_status
from geopt_robotics.openfoam import _write_case_files
from geopt_robotics.pose_dataset import pose_split, validate_pose_inventory
from geopt_robotics.pose_results import summarize_pose_histories
from geopt_robotics.steady_hifi import (
    domain_geometry,
    first_layer_thickness,
    layer_total_thickness,
    mesh_quality,
    prepare_mesh,
)
from geopt_robotics.train import validate_training_manifest
from geopt_robotics.winds import Wind, configured_winds


def test_wind_matrix_is_disjoint_and_has_sixteen_cases():
    config = {"winds": {
        "train": [[2, -20], [2, 0]],
        "validation": [[4, 0]],
        "test": [[3, -10]],
    }}
    winds = configured_winds(config)
    assert len(winds) == 4
    assert len({wind.case_id for wind in winds}) == 4
    assert np.allclose(Wind("test", 2, 0).vector, [-2, 0, 0], atol=1e-7)
    assert np.allclose(Wind("test", 2, 90).vector, [0, -2, 0], atol=1e-7)


def test_features_keep_checkpoint_width():
    points = np.asarray([[0, 0, 0], [1, 2, 3]], dtype=np.float32)
    bounds = np.asarray([[0, 0, 0], [1, 2, 3]], dtype=np.float32)
    normals = np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    wind = Wind("train", 4, 0)
    volume = volume_features(points, bounds, np.asarray([0.1, 0.2]), normals, wind)
    surface = surface_features(points, bounds, normals, wind)
    assert volume.shape == (2, 11)
    assert surface.shape == (2, 11)
    assert np.isfinite(volume).all()
    assert np.isfinite(surface).all()


def test_geometry_normalization_has_five_unit_x_extent():
    points = np.asarray([[-1, 0, 0], [3, 0, 0]], dtype=np.float32)
    bounds = np.asarray([[-1, -2, -3], [3, 2, 3]], dtype=np.float32)
    normalized, scale, center = normalize_geometry(points, bounds)
    assert np.isclose(np.ptp(normalized[:, 0]), 5.0)
    assert np.isclose(scale, 1.25)
    assert np.allclose(center, [1, 0, 0])


def test_convergence_requires_force_and_continuity(tmp_path: Path):
    iterations = []
    for index in range(1, 501):
        iterations.append(
            f"Time = {index}\n"
            "smoothSolver:  Solving for Ux, Initial residual = 1e-4, Final residual = 1e-6, No Iterations 2\n"
            "time step continuity errors : sum local = 1e-7, global = 1e-8, cumulative = 1e-6\n"
            "    Total    : (4.8 0.1 0.2)\n"
            "    Total    : (0.01 0.02 0.03)\n"
        )
    log = tmp_path / "simpleFoam.log"
    log.write_text("".join(iterations) + "End\n", encoding="utf-8")
    config = {"openfoam": {"min_iterations": 500, "force_cv_limit": 0.005, "continuity_limit": 1e-5}}
    status = convergence_status(log, config)
    assert status["accepted"]
    assert status["latest_time"] == 500


def _hifi_config(tmp_path: Path, ground: bool = False) -> dict:
    surface = tmp_path / "surface.obj"
    surface.write_text(
        "v -0.2 -0.3 -1\nv 0.2 -0.3 -1\nv 0 0.3 -1\nv 0 0 1\n"
        "f 1 2 3\nf 1 4 2\nf 2 4 3\nf 3 4 1\n",
        encoding="ascii",
    )
    return {
        "run_root": str(tmp_path),
        "geometry": {"production_surface": str(surface)},
        "openfoam": {"nu_m2_s": 1.5e-5, "density_kg_m3": 1.225,
                     "turbulence_intensity": 0.01, "turbulence_length_scale_m": 0.133,
                     "ranks": 4, "min_iterations": 1000},
        "steady_hifi": {
            "reference_length_m": 2.0,
            "domain": {"upstream_lengths": 5, "downstream_lengths": 10,
                       "lateral_lengths": 5, "vertical_lengths": 5},
            "ground": {"enabled": ground, "velocity_m_s": [-3, 0, 0]},
            "layers": {"design_speed_m_s": 8, "target_y_plus": 1,
                       "count": 20, "expansion_ratio": 1.2},
        },
    }


def test_hifi_domain_and_layers_follow_headwind(tmp_path: Path):
    config = _hifi_config(tmp_path)
    domain = domain_geometry(config)
    assert np.isclose(domain["domain_min"][0], -20.2)
    assert np.isclose(domain["domain_max"][0], 10.2)
    first = first_layer_thickness(config)
    assert 5e-5 < first < 2e-4
    assert layer_total_thickness(first, 20, 1.2) > 0.01
    root = prepare_mesh(config, "medium")
    snappy = (root / "system/snappyHexMeshDict").read_text()
    assert "addLayers true;" in snappy
    assert '"robot.*" { nSurfaceLayers 20; }' in snappy
    assert "wake" in snappy
    assert (root / "system/controlDict").exists()
    assert (root / "system/fvSchemes").exists()
    assert (root / "system/fvSolution").exists()


def test_hifi_farfield_and_optional_moving_ground(tmp_path: Path):
    config = _hifi_config(tmp_path, ground=True)
    case = tmp_path / "case"
    _write_case_files(case, config, Wind("test", 3, 0))
    velocity = (case / "0/U").read_text()
    pressure = (case / "0/p").read_text()
    assert "internalField uniform (-3 -0 0)" in velocity
    assert "x_max { type freestream;" in velocity
    assert "ground { type movingWallVelocity; value uniform (-3 0 0); }" in velocity
    assert "x_min { type freestreamPressure;" in pressure


def test_mesh_quality_gate(tmp_path: Path):
    log = tmp_path / "checkMesh.log"
    log.write_text(
        "cells: 12345\nMax non-orthogonality = 64.2 average: 7\n"
        "Max skewness = 3.8 OK.\nMesh OK.\n",
        encoding="ascii",
    )
    quality = mesh_quality(log)
    assert quality["accepted"]
    assert quality["cells"] == 12345


def test_pose_split_is_balanced_and_has_no_duplicate_surfaces():
    config = {"pose_dataset": {
        "train_phases": [0, 1, 2, 3, 6, 7, 8],
        "validation_phases": [9],
        "test_phases": [4, 5],
    }}
    rows = []
    for robot in ("Unitree_H1_h1", "Unitree_G1_g1_29dof"):
        for phase in range(10):
            rows.append({
                "robot": robot,
                "phase": phase,
                "case_id": f"{robot}_{phase}",
                "cfd_surface_sha256": f"{robot}_{phase}",
                "mesh_ready": True,
                "converged": True,
            })
    validate_pose_inventory(config, {"rows": rows})
    assert pose_split(config, 4) == "test"
    assert pose_split(config, 9) == "validation"


def test_training_manifest_rejects_point_level_or_incomplete_split(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    rows = [
        {"robot": "H1", "phase": phase, "geometry_sha256": str(phase),
         "split": "train", "case_id": str(phase), "path": "unused"}
        for phase in range(19)
    ]
    (dataset / "manifest.json").write_text(json.dumps({"cases": rows}), encoding="utf-8")
    config = {"run_root": str(tmp_path), "pose_dataset": {}}
    with np.testing.assert_raises(RuntimeError):
        validate_training_manifest(config)


def test_pose_convergence_uses_a_target_reached_by_every_run():
    def rows(values):
        return [
            {"epoch": index + 1, "train_mse": value, "validation_relative_l2": value,
             "epoch_seconds": 2.0, "cumulative_seconds": 2.0 * (index + 1),
             "learning_rate": 1e-3}
            for index, value in enumerate(values)
        ]
    histories = {
        "pretrained": {17: rows([0.8, 0.4, 0.2]), 29: rows([0.9, 0.5, 0.3])},
        "scratch": {17: rows([0.9, 0.6, 0.4]), 29: rows([1.0, 0.7, 0.5])},
    }
    summary = summarize_pose_histories(histories)
    assert np.isclose(summary["common_validation_target"], 0.5)
    assert summary["runs"]["pretrained"]["17"]["epoch_to_common_target"] == 2
    assert summary["runs"]["scratch"]["29"]["epoch_to_common_target"] == 3
