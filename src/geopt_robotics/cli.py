from __future__ import annotations

import argparse
import json

from .config import load_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GeoPT for Robotics pipeline")
    parser.add_argument("--config", default="configs/h1_a1mm_16wind.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("diagnose-geometry")
    commands.add_parser("prepare-cases")
    mesh = commands.add_parser("build-mesh")
    mesh.add_argument("--level", required=True, choices=("coarse", "medium", "fine"))
    mesh.add_argument("--prepare-only", action="store_true")
    validate = commands.add_parser("validate-cfd")
    validate.add_argument("--case-id", required=True)
    commands.add_parser("grid-study")
    commands.add_parser("run-pilot")
    commands.add_parser("quality-report")
    run = commands.add_parser("run-cfd")
    run.add_argument("--case-id", required=True)
    run.add_argument("--keep-processors", action="store_true")
    batch = commands.add_parser("run-cfd-matrix")
    batch.add_argument("--workers", type=int, default=1)
    export = commands.add_parser("export-dataset")
    export.add_argument("--case-id")
    pose_export = commands.add_parser("export-pose-dataset")
    pose_export.add_argument("--case-id")
    train = commands.add_parser("train")
    train.add_argument("--task", choices=("volume", "surface"))
    train.add_argument("--initialization", choices=("pretrained", "scratch"))
    train.add_argument("--seed", type=int)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--task", choices=("volume", "surface"))
    evaluate.add_argument("--initialization", choices=("pretrained", "scratch"))
    evaluate.add_argument("--seed", type=int)
    plot = commands.add_parser("plot-comparison")
    plot.add_argument("--task", required=True, choices=("volume", "surface"))
    plot.add_argument("--initialization", default="pretrained", choices=("pretrained", "scratch"))
    plot.add_argument("--seed", type=int, default=17)
    plot.add_argument("--case-id", required=True)
    error_map = commands.add_parser("plot-error-map")
    error_map.add_argument("--task", default="volume", choices=("volume", "surface"))
    error_map.add_argument("--initialization", default="pretrained", choices=("pretrained", "scratch"))
    error_map.add_argument("--seed", type=int, default=17)
    error_map.add_argument("--case-id")
    error_map_3d = commands.add_parser("plot-error-map-3d")
    error_map_3d.add_argument("--initialization", default="pretrained", choices=("pretrained", "scratch"))
    error_map_3d.add_argument("--seed", type=int, default=17)
    error_map_3d.add_argument("--case-id")
    commands.add_parser("plot-pose-convergence")
    paired_convergence = commands.add_parser("plot-paired-seed-convergence")
    paired_convergence.add_argument("--seed", type=int, default=17)
    commands.add_parser("pose-report")
    commands.add_parser("report")
    return parser


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "diagnose-geometry":
        from .geometry import diagnose_geometry
        result = diagnose_geometry(config)
    elif args.command == "prepare-cases":
        from .openfoam import prepare_cases
        result = {"cases": [str(path) for path in prepare_cases(config)]}
    elif args.command == "build-mesh":
        from .steady_hifi import build_mesh
        result = build_mesh(config, args.level, prepare_only=args.prepare_only)
    elif args.command == "validate-cfd":
        from .steady_hifi import validate_cfd_case
        result = validate_cfd_case(config, args.case_id)
    elif args.command == "grid-study":
        from .steady_hifi import grid_study
        result = grid_study(config)
    elif args.command == "run-pilot":
        from .openfoam import prepare_pilot_case, run_case
        from .steady_hifi import validate_cfd_case
        case = prepare_pilot_case(config)
        result = {"solver": run_case(config, case.name),
                  "quality": validate_cfd_case(config, case.name)}
    elif args.command == "quality-report":
        from .steady_hifi import quality_report
        result = {"report": str(quality_report(config))}
    elif args.command == "run-cfd":
        from .openfoam import run_case
        result = run_case(config, args.case_id, cleanup=not args.keep_processors)
    elif args.command == "run-cfd-matrix":
        from .openfoam import run_case_matrix
        result = run_case_matrix(config, workers=args.workers)
    elif args.command == "export-dataset":
        from .dataset import export_dataset
        result = export_dataset(config, args.case_id)
    elif args.command == "export-pose-dataset":
        from .pose_dataset import export_pose_dataset
        result = export_pose_dataset(config, args.case_id)
    elif args.command == "train":
        from .train import train_matrix
        result = train_matrix(config, args.task, args.initialization, args.seed)
    elif args.command == "evaluate":
        from .evaluate import evaluate_matrix
        result = evaluate_matrix(config, args.task, args.initialization, args.seed)
    elif args.command == "plot-comparison":
        from .visualize import visualize_case
        result = {"figures": [str(path) for path in visualize_case(
            config, args.task, args.initialization, args.seed, args.case_id
        )]}
    elif args.command == "plot-error-map":
        from .visualize import visualize_error_maps
        result = {"figures": [str(path) for path in visualize_error_maps(
            config, args.task, args.initialization, args.seed, args.case_id
        )]}
    elif args.command == "plot-error-map-3d":
        from .visualize import visualize_error_maps_3d
        result = {"figures": [str(path) for path in visualize_error_maps_3d(
            config, args.initialization, args.seed, args.case_id
        )]}
    elif args.command == "plot-pose-convergence":
        from .pose_results import plot_pose_convergence
        result = plot_pose_convergence(config)
    elif args.command == "plot-paired-seed-convergence":
        from .pose_results import plot_paired_seed_convergence
        result = plot_paired_seed_convergence(config, args.seed)
    elif args.command == "pose-report":
        from .pose_results import build_pose_report
        result = {"report": str(build_pose_report(config))}
    elif args.command == "report":
        from .report import build_report
        result = {"report": str(build_report(config))}
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
