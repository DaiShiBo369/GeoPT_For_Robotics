from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch


TENSOR_KEYS = (
    "query_xyz",
    "static_fx",
    "previous_state",
    "previous_mask",
    "boundary_feat",
    "target_state",
    "loss_mask",
    "loss_weight",
)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = dict(batch)
    for key in TENSOR_KEYS:
        if key in moved:
            moved[key] = moved[key].to(device, non_blocking=True)
    return moved


def weighted_masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Return point-weighted channel MSE, normalized per batch sample."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "prediction and target must have the same [B,N,C] shape; "
            f"got {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if mask.shape != prediction.shape[:2] or weight.shape != mask.shape:
        raise ValueError("mask and weight must have shape [B,N] matching prediction")
    active_weight = weight.to(prediction.dtype) * mask.to(prediction.dtype)
    denominator = active_weight.sum(dim=1)
    if torch.any(denominator <= 0):
        bad = torch.nonzero(denominator <= 0, as_tuple=False).flatten().tolist()
        raise ValueError(f"batch samples have no positive supervised weight: {bad}")
    point_mse = torch.mean(torch.square(prediction - target), dim=-1)
    return torch.mean(torch.sum(point_mse * active_weight, dim=1) / denominator)


def weighted_relative_l2(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction and target must have the same [B,N,C] shape")
    active_weight = (weight * mask.to(weight.dtype)).unsqueeze(-1)
    numerator = torch.sum(active_weight * torch.square(prediction - target), dim=(1, 2))
    denominator = torch.sum(active_weight * torch.square(target), dim=(1, 2))
    return torch.sqrt(numerator / torch.clamp(denominator, min=eps))


def run_one_step_epoch(
    model: torch.nn.Module,
    batches: Iterable[dict[str, Any]],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    persistence_sum = 0.0
    sample_count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for raw_batch in batches:
            batch = _to_device(raw_batch, device)
            prediction = model(
                batch["query_xyz"],
                batch["static_fx"],
                batch["previous_state"],
                batch["boundary_feat"],
            )
            loss = weighted_masked_mse(
                prediction,
                batch["target_state"],
                batch["loss_mask"],
                batch["loss_weight"],
            )
            persistence = weighted_masked_mse(
                batch["previous_state"],
                batch["target_state"],
                batch["loss_mask"],
                batch["loss_weight"],
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            batch_size = int(prediction.shape[0])
            loss_sum += float(loss.detach()) * batch_size
            persistence_sum += float(persistence.detach()) * batch_size
            sample_count += batch_size
    if sample_count == 0:
        raise ValueError("one-step epoch received no samples")
    return {
        "loss": loss_sum / sample_count,
        "persistence_loss": persistence_sum / sample_count,
        "samples": float(sample_count),
    }


def rollout_trajectory(
    model: torch.nn.Module,
    dataset: Any,
    trajectory_id: str,
    device: torch.device,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run a pure autoregressive rollout after the first ground-truth state."""
    indices = dataset.sample_indices_for_trajectory(trajectory_id)
    if max_steps is not None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        indices = indices[:max_steps]
    if not indices:
        raise ValueError(f"trajectory {trajectory_id!r} contains no transitions")

    model.eval()
    per_step_relative_l2: list[float] = []
    per_step_mse: list[float] = []
    channel_squared_error: np.ndarray | None = None
    channel_target_square: np.ndarray | None = None
    supervised_weight = 0.0
    current_state: torch.Tensor | None = None
    with torch.no_grad():
        for sample_index in indices:
            sample = _to_device(dataset[sample_index], device)
            previous_mask = sample["previous_mask"].unsqueeze(0)
            if current_state is None:
                current_state = sample["previous_state"].unsqueeze(0)
            else:
                current_state = current_state * previous_mask.unsqueeze(-1).to(current_state.dtype)
            target = sample["target_state"].unsqueeze(0)
            loss_mask = sample["loss_mask"].unsqueeze(0)
            loss_weight = sample["loss_weight"].unsqueeze(0)
            current_state = model(
                sample["query_xyz"].unsqueeze(0),
                sample["static_fx"].unsqueeze(0),
                current_state,
                sample["boundary_feat"].unsqueeze(0),
            )
            mse = weighted_masked_mse(current_state, target, loss_mask, loss_weight)
            relative_l2 = weighted_relative_l2(current_state, target, loss_mask, loss_weight)
            per_step_mse.append(float(mse))
            per_step_relative_l2.append(float(relative_l2.item()))
            effective = (
                loss_weight * loss_mask.to(loss_weight.dtype)
            ).unsqueeze(-1)
            squared_error = torch.sum(
                effective * torch.square(current_state - target), dim=(0, 1)
            ).cpu().numpy()
            target_square = torch.sum(
                effective * torch.square(target), dim=(0, 1)
            ).cpu().numpy()
            if channel_squared_error is None:
                channel_squared_error = np.zeros_like(squared_error, dtype=np.float64)
                channel_target_square = np.zeros_like(target_square, dtype=np.float64)
            channel_squared_error += squared_error
            channel_target_square += target_square
            supervised_weight += float(effective.sum())

    assert channel_squared_error is not None and channel_target_square is not None
    channel_rmse = np.sqrt(channel_squared_error / supervised_weight)
    channel_relative_l2 = np.sqrt(
        channel_squared_error / np.maximum(channel_target_square, np.finfo(np.float64).tiny)
    )
    return {
        "trajectory_id": trajectory_id,
        "steps": len(indices),
        "mse_mean": float(np.mean(per_step_mse)),
        "relative_l2_mean": float(np.mean(per_step_relative_l2)),
        "relative_l2_final": per_step_relative_l2[-1],
        "channel_rmse": channel_rmse.tolist(),
        "channel_relative_l2": channel_relative_l2.tolist(),
        "per_step_mse": per_step_mse,
        "per_step_relative_l2": per_step_relative_l2,
    }
