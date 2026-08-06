from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import resource
import sys
import time
from argparse import Namespace
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dynamic_cfd.diagnostic_overfit import fit_diagnostic_normalizer, load_diagnostic_sequence
from dynamic_cfd.training import weighted_masked_mse, weighted_relative_l2
from models.DynamicTransolver import Model, load_geopt_backbone


CHECKPOINT = Path("/essfs10/daishibo/code/GeoPT/checkpoints/GeoPT_8layers.pt")
CHECKPOINT_SHA = "c0b1b9c4e5d533dbc249190d3d1fbe8e6b066b36d325cf4377cc0d613c02d1c2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overfit all transitions in a diagnostic CFD sequence")
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--points", type=int, required=True)
    parser.add_argument("--expected-frames", type=int, default=200)
    parser.add_argument("--initialization", choices=("geopt_pretrained", "from_scratch"), required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-source-speed", type=float)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--rollout-finetune", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--inference-warmup", type=int, default=50)
    parser.add_argument("--inference-repeats", type=int, default=200)
    parser.add_argument("--stop-on-pass", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def model_args(state_dim: int) -> Namespace:
    return Namespace(
        fun_dim=11, space_dim=3, state_dim=state_dim, boundary_dim=8,
        n_hidden=256, n_heads=8, n_layers=8, mlp_ratio=2, out_dim=state_dim,
        slice_num=32, dropout=0.0, act="gelu", geotype="unstructured",
        shapelist=None, checkpoint=False, unified_pos=False,
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mib(value: int) -> float:
    return float(value) / 2**20


def tensors_to_device(sequence: dict, device: torch.device) -> dict:
    result = dict(sequence)
    for key in ("query_xyz", "static_fx", "boundary_feat", "state", "active_mask", "loss_weight"):
        result[key] = torch.from_numpy(np.ascontiguousarray(sequence[key])).to(device)
    return result


def transition_loss(model: Model, data: dict, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    previous = data["state"][index].unsqueeze(0)
    target = data["state"][index + 1].unsqueeze(0)
    mask = data["active_mask"][index + 1].unsqueeze(0)
    weight = data["loss_weight"].unsqueeze(0)
    prediction = model(
        data["query_xyz"].unsqueeze(0), data["static_fx"][index + 1].unsqueeze(0),
        previous, data["boundary_feat"][index].unsqueeze(0),
    )
    loss = weighted_masked_mse(prediction, target, mask, weight)
    relative = weighted_relative_l2(prediction, target, mask, weight).mean()
    return loss, relative, prediction


def evaluate_one_step(model: Model, data: dict) -> dict:
    losses, relatives = [], []
    model.eval()
    with torch.inference_mode():
        for index in range(data["state"].shape[0] - 1):
            loss, relative, _ = transition_loss(model, data, index)
            losses.append(float(loss))
            relatives.append(float(relative))
    values = np.asarray(relatives)
    return {
        "loss_mean": float(np.mean(losses)), "relative_l2_mean": float(values.mean()),
        "relative_l2_p95": float(np.percentile(values, 95)), "relative_l2_max": float(values.max()),
        "per_transition_loss": losses, "per_transition_relative_l2": relatives,
    }


def persistence_one_step(data: dict) -> dict:
    losses, relatives = [], []
    with torch.inference_mode():
        for index in range(data["state"].shape[0] - 1):
            previous = data["state"][index].unsqueeze(0)
            target = data["state"][index + 1].unsqueeze(0)
            mask = data["active_mask"][index + 1].unsqueeze(0)
            weight = data["loss_weight"].unsqueeze(0)
            losses.append(float(weighted_masked_mse(previous, target, mask, weight)))
            relatives.append(float(weighted_relative_l2(previous, target, mask, weight).mean()))
    return {"loss_mean": float(np.mean(losses)), "relative_l2_mean": float(np.mean(relatives)),
            "per_transition_loss": losses, "per_transition_relative_l2": relatives}


def rollout(model: Model | None, data: dict) -> dict:
    predictions = [data["state"][0].detach().cpu().numpy()]
    current = data["state"][0].unsqueeze(0)
    losses, relatives = [], []
    model_name = "persistence" if model is None else "model"
    if model is not None:
        model.eval()
    context = torch.inference_mode()
    synchronize(data["query_xyz"].device)
    started = time.perf_counter()
    with context:
        for index in range(data["state"].shape[0] - 1):
            previous_mask = data["active_mask"][index].view(1, -1, 1).to(current.dtype)
            current = current * previous_mask
            if model is not None:
                current = model(
                    data["query_xyz"].unsqueeze(0), data["static_fx"][index + 1].unsqueeze(0),
                    current, data["boundary_feat"][index].unsqueeze(0),
                )
            target = data["state"][index + 1].unsqueeze(0)
            mask = data["active_mask"][index + 1].unsqueeze(0)
            weight = data["loss_weight"].unsqueeze(0)
            losses.append(float(weighted_masked_mse(current, target, mask, weight)))
            relatives.append(float(weighted_relative_l2(current, target, mask, weight).mean()))
            predictions.append(current[0].detach().cpu().numpy())
    synchronize(data["query_xyz"].device)
    rollout_seconds = time.perf_counter() - started
    values = np.asarray(relatives)
    return {
        "name": model_name, "loss_mean": float(np.mean(losses)),
        "relative_l2_mean": float(values.mean()), "relative_l2_p95": float(np.percentile(values, 95)),
        "relative_l2_final": float(values[-1]), "relative_l2_max": float(values.max()),
        "per_step_loss": losses, "per_step_relative_l2": relatives,
        "rollout_seconds": rollout_seconds,
        "frames_per_second": len(relatives) / rollout_seconds,
        "predictions": np.asarray(predictions, dtype=np.float32),
    }


def one_step_passed(metrics: dict, persistence: dict) -> bool:
    return (
        metrics["relative_l2_mean"] <= 0.01 and metrics["relative_l2_p95"] <= 0.02
        and metrics["relative_l2_max"] <= 0.05
        and persistence["loss_mean"] / max(metrics["loss_mean"], 1e-30) >= 100.0
    )


def rollout_passed(metrics: dict) -> bool:
    return (
        np.isfinite(metrics["per_step_relative_l2"]).all()
        and metrics["relative_l2_mean"] <= 0.05
        and metrics["relative_l2_p95"] <= 0.10
        and metrics["relative_l2_final"] <= 0.10
    )


def scheduled_lr(step: int, total: int, warmup: int, high: float, low: float) -> float:
    if step < warmup:
        return high * float(step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup - 1, 1)
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * progress))


def train_teacher_forced(model: Model, data: dict, args, output: Path, persistence: dict) -> tuple[list[dict], list[dict], dict]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    transitions = data["state"].shape[0] - 1
    total_updates, warmup_updates = args.epochs * transitions, args.warmup_epochs * transitions
    generator = np.random.default_rng(args.seed)
    epoch_rows, step_rows = [], []
    best, consecutive, update = float("inf"), 0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in generator.permutation(transitions):
            lr = scheduled_lr(update, total_updates, warmup_updates, args.lr, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            synchronize(data["query_xyz"].device)
            tick = time.perf_counter()
            loss, _, _ = transition_loss(model, data, int(index))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            synchronize(data["query_xyz"].device)
            update += 1
            step_rows.append({"update": update, "epoch": epoch, "transition": int(index),
                              "loss": float(loss), "lr": lr, "grad_norm": float(grad),
                              "step_seconds": time.perf_counter() - tick})
        metrics = evaluate_one_step(model, data)
        reduction = persistence["loss_mean"] / max(metrics["loss_mean"], 1e-30)
        passed = one_step_passed(metrics, persistence)
        consecutive = consecutive + 1 if passed else 0
        row = {"epoch": epoch, "updates": update, "loss_mean": metrics["loss_mean"],
               "relative_l2_mean": metrics["relative_l2_mean"], "relative_l2_p95": metrics["relative_l2_p95"],
               "relative_l2_max": metrics["relative_l2_max"], "loss_reduction": reduction,
               "passed": passed, "elapsed_seconds": time.perf_counter() - started}
        epoch_rows.append(row)
        write_csv(output / "teacher_epoch_history.csv", epoch_rows)
        write_csv(output / "teacher_step_history.csv", step_rows)
        print(json.dumps(row, sort_keys=True), flush=True)
        if metrics["relative_l2_mean"] < best:
            best = metrics["relative_l2_mean"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics}, output / "teacher_best.pt")
        if args.stop_on_pass and consecutive >= 5:
            break
    checkpoint = torch.load(output / "teacher_best.pt", map_location=data["query_xyz"].device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return epoch_rows, step_rows, evaluate_one_step(model, data)


def train_rollout_windows(model: Model, data: dict, output: Path, max_grad_norm: float) -> list[dict]:
    rows, best = [], float("inf")
    device = data["query_xyz"].device
    for window, epochs in ((4, 20), (8, 20), (16, 40)):
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=args.weight_decay)
        for epoch in range(1, epochs + 1):
            model.train()
            for start in range(0, data["state"].shape[0] - 1, window):
                end = min(start + window, data["state"].shape[0] - 1)
                current = data["state"][start].unsqueeze(0)
                losses = []
                for index in range(start, end):
                    current = current * data["active_mask"][index].view(1, -1, 1).to(current.dtype)
                    current = model(data["query_xyz"].unsqueeze(0), data["static_fx"][index + 1].unsqueeze(0),
                                    current, data["boundary_feat"][index].unsqueeze(0))
                    losses.append(weighted_masked_mse(current, data["state"][index + 1].unsqueeze(0),
                                                      data["active_mask"][index + 1].unsqueeze(0),
                                                      data["loss_weight"].unsqueeze(0)))
                loss = torch.stack(losses).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            if epoch % 5 == 0 or epoch == epochs:
                metrics = rollout(model, data)
                row = {"window": window, "epoch": epoch, "relative_l2_mean": metrics["relative_l2_mean"],
                       "relative_l2_p95": metrics["relative_l2_p95"], "relative_l2_final": metrics["relative_l2_final"]}
                rows.append(row)
                write_csv(output / "rollout_finetune_history.csv", rows)
                print(json.dumps(row, sort_keys=True), flush=True)
                if metrics["relative_l2_mean"] < best:
                    best = metrics["relative_l2_mean"]
                    torch.save({"model": model.state_dict(), "metrics": {k:v for k,v in metrics.items() if k != "predictions"}},
                               output / "rollout_best.pt")
    if (output / "rollout_best.pt").is_file():
        model.load_state_dict(torch.load(output / "rollout_best.pt", map_location=device, weights_only=True)["model"])
    return rows


def inference_benchmark(model: Model, data: dict, warmup: int, repeats: int) -> dict:
    device = data["query_xyz"].device
    inputs = (data["query_xyz"].unsqueeze(0), data["static_fx"][1].unsqueeze(0),
              data["state"][0].unsqueeze(0), data["boundary_feat"][0].unsqueeze(0))
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            prediction = model(*inputs)
        synchronize(device)
        if device.type == "cuda":
            baseline = torch.cuda.memory_allocated(device); torch.cuda.reset_peak_memory_stats(device)
            pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
            for start, end in pairs:
                start.record(); prediction = model(*inputs); end.record()
            synchronize(device)
            values = np.asarray([a.elapsed_time(b) for a,b in pairs])
            memory = {"baseline_allocated_mib": mib(baseline), "peak_allocated_mib": mib(torch.cuda.max_memory_allocated(device)),
                      "incremental_peak_allocated_mib": mib(max(torch.cuda.max_memory_allocated(device)-baseline,0)),
                      "peak_reserved_mib": mib(torch.cuda.max_memory_reserved(device))}
        else:
            values=[]
            for _ in range(repeats):
                tick=time.perf_counter(); prediction=model(*inputs); values.append((time.perf_counter()-tick)*1000)
            values=np.asarray(values); memory={}
    return {"scope":"model_forward_only", "warmup":warmup, "repeats":repeats, "output_shape":list(prediction.shape),
            "latency_ms":{"mean":float(values.mean()),"median":float(np.median(values)),"p95":float(np.percentile(values,95)),
                          "min":float(values.min()),"max":float(values.max()),"std":float(values.std())},
            "frames_per_second":float(1000/values.mean()), "memory":memory}


def save_predictions(path: Path, sequence: dict, normalizer, model_rollout: dict, persistence: dict) -> dict:
    normalized = model_rollout.pop("predictions")
    persistence.pop("predictions", None)
    raw = np.zeros_like(normalized)
    speed_max = 0.0
    for frame in range(normalized.shape[0]):
        active = sequence["active_mask"][frame]
        raw[frame, active] = normalizer.decode(normalized[frame, active])
        if np.any(active):
            speed_max = max(speed_max, float(np.linalg.norm(raw[frame, active, :3], axis=1).max()))
    with h5py.File(sequence["hdf5_path"], "r") as source:
        target_raw = np.asarray(source["state_raw"][:, sequence["indices"]], dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("times", data=sequence["times"])
        handle.create_dataset("point_indices", data=sequence["indices"])
        handle.create_dataset("prediction_raw", data=raw, compression="gzip", chunks=(1, min(raw.shape[1],8192),4))
        handle.create_dataset("target_raw", data=target_raw, compression="gzip", chunks=(1,min(raw.shape[1],8192),4))
        handle.create_dataset("active_mask", data=sequence["active_mask"], compression="gzip")
    return {"predicted_speed_max_m_per_s": speed_max, "bounded_speed": speed_max <= 20.0}


def plot_results(output: Path, epoch_rows: list[dict], one_step: dict, roll: dict, persistence: dict, times: np.ndarray) -> None:
    fig, axes = plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
    axes[0].plot([r["epoch"] for r in epoch_rows],[r["relative_l2_mean"] for r in epoch_rows],label="one-step mean")
    axes[0].plot([r["epoch"] for r in epoch_rows],[r["relative_l2_p95"] for r in epoch_rows],label="one-step p95")
    axes[0].set_yscale("log"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Relative L2"); axes[0].grid(alpha=.25); axes[0].legend(frameon=False)
    axes[1].plot(times[1:],one_step["per_transition_relative_l2"],label="teacher-forced")
    axes[1].plot(times[1:],roll["per_step_relative_l2"],label="autoregressive")
    axes[1].plot(times[1:],persistence["per_step_relative_l2"],label="persistence",linestyle="--")
    axes[1].set_yscale("log"); axes[1].set_xlabel("Time [s]"); axes[1].set_ylabel("Relative L2"); axes[1].grid(alpha=.25); axes[1].legend(frameon=False)
    fig.savefig(output/"sequence_overfit.png",dpi=220); plt.close(fig)


def main() -> None:
    args=parse_args(); args.hdf5=args.hdf5.resolve(); args.output_dir=args.output_dir.resolve(); args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    with h5py.File(args.hdf5,"r") as h: u_ref=float(h.attrs["u_ref_m_per_s"]); l_ref=float(h.attrs["l_ref_m"])
    normalizer=fit_diagnostic_normalizer(
        str(args.hdf5), u_ref_m_per_s=u_ref, l_ref_m=l_ref,
        max_speed_m_per_s=args.max_source_speed,
    )
    sequence=load_diagnostic_sequence(
        str(args.hdf5), normalizer, point_count=args.points,
        max_speed_m_per_s=args.max_source_speed,
    )
    if sequence["state"].shape[0] != args.expected_frames:
        raise ValueError(f"sequence has {sequence['state'].shape[0]} frames, expected {args.expected_frames}")
    device=torch.device(args.device); data=tensors_to_device(sequence,device)
    model=Model(model_args(sequence["state"].shape[-1])); load=None
    if args.initialization=="geopt_pretrained": load=load_geopt_backbone(model,CHECKPOINT,expected_sha256=CHECKPOINT_SHA)
    resume = None
    if args.resume_checkpoint is not None:
        checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        resume = {"path": str(args.resume_checkpoint.resolve()),
                  "sha256": sha256_file(args.resume_checkpoint),
                  "source_epoch": checkpoint.get("epoch")}
    model.to(device); optimizer_params=sum(p.numel() for p in model.parameters())
    manifest={"diagnostic_only":True,"training_data_eligible":False,"hdf5":str(args.hdf5),"hdf5_sha256":sha256_file(args.hdf5),
              "frames":args.expected_frames,"transitions":args.expected_frames-1,"points":args.points,"initialization":args.initialization,"seed":args.seed,
              "parameter_count":optimizer_params,"checkpoint_load":load,"resume_checkpoint":resume,
              "source_speed_filter_m_per_s":args.max_source_speed,"normalizer":normalizer.to_dict(),
              "args":{key:(str(value) if isinstance(value,Path) else value) for key,value in vars(args).items()}}
    write_json(args.output_dir/"run_manifest.json",manifest)
    persistence_step=persistence_one_step(data); persistence_roll=rollout(None,data)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    epoch_rows,step_rows,one_step=train_teacher_forced(model,data,args,args.output_dir,persistence_step)
    roll=rollout(model,data); stage_a_roll={k:v for k,v in roll.items() if k!="predictions"}; write_json(args.output_dir/"stage_a_rollout.json",stage_a_roll)
    rollout_rows=[]
    if one_step_passed(one_step,persistence_step) and not rollout_passed(roll) and args.rollout_finetune:
        rollout_rows=train_rollout_windows(model,data,args.output_dir,args.max_grad_norm); one_step=evaluate_one_step(model,data); roll=rollout(model,data)
    bounded=save_predictions(args.output_dir/"rollout_predictions.h5",sequence,normalizer,roll,persistence_roll)
    training_memory={"process_max_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0}
    if device.type=="cuda": training_memory.update({"peak_allocated_mib":mib(torch.cuda.max_memory_allocated(device)),"peak_reserved_mib":mib(torch.cuda.max_memory_reserved(device))})
    inference=inference_benchmark(model,data,args.inference_warmup,args.inference_repeats)
    plot_results(args.output_dir,epoch_rows,one_step,roll,persistence_roll,sequence["times"])
    summary={"status":"passed" if one_step_passed(one_step,persistence_step) and rollout_passed(roll) and bounded["bounded_speed"] else "threshold_not_reached",
             "diagnostic_only":True,"initialization":args.initialization,"points":args.points,"epochs_completed":len(epoch_rows),
             "teacher_forced":one_step,"persistence_one_step":persistence_step,
             "rollout":{k:v for k,v in roll.items() if k!="predictions"},"persistence_rollout":{k:v for k,v in persistence_roll.items() if k!="predictions"},
             "rollout_finetune_history":rollout_rows,"boundedness":bounded,"single_frame_inference":inference,"training_memory":training_memory}
    write_json(args.output_dir/"summary.json",summary); print(json.dumps({k:v for k,v in summary.items() if k not in ("teacher_forced","persistence_one_step","rollout","persistence_rollout")},indent=2),flush=True)


if __name__=="__main__": main()
