from __future__ import annotations

import json
import random
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import sha256


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(config: dict) -> torch.nn.Module:
    geopt_root = str(Path(config["model"]["geopt_root"]).resolve())
    if geopt_root not in sys.path:
        sys.path.insert(0, geopt_root)
    from models.Transolver import Model

    args = Namespace(
        fun_dim=11, space_dim=3, n_hidden=int(config["model"]["hidden"]),
        n_heads=int(config["model"]["heads"]), n_layers=int(config["model"]["layers"]),
        mlp_ratio=int(config["model"]["mlp_ratio"]), out_dim=4,
        slice_num=int(config["model"]["slices"]), dropout=0.0, act="gelu",
        geotype="unstructured", shapelist=None, checkpoint=False, unified_pos=False,
    )
    return Model(args)


def load_pretrained_backbone(model: torch.nn.Module, path: str | Path, expected_sha256: str | None = None) -> dict:
    actual_sha256 = sha256(path)
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise RuntimeError(f"GeoPT checkpoint SHA256 mismatch: {actual_sha256} != {expected_sha256}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    current = model.state_dict()
    excluded = ("mlp2", "ln_3")
    filtered = {key: value for key, value in state.items()
                if key in current and current[key].shape == value.shape
                and not any(token in key for token in excluded)}
    if len(filtered) != 165:
        raise RuntimeError(f"Expected 165 compatible GeoPT tensors, found {len(filtered)}")
    current.update(filtered)
    model.load_state_dict(current)
    return {"path": str(path), "sha256": actual_sha256, "loaded_tensors": len(filtered),
            "source_tensors": len(state), "excluded": list(excluded)}


class FlowCases(Dataset):
    def __init__(self, rows: list[dict], task: str, point_count: int, seed: int,
                 x_mean=None, x_std=None, y_mean=None, y_std=None):
        self.rows = rows
        self.task = task
        self.point_count = point_count
        self.seed = seed
        self.x_mean, self.x_std = x_mean, x_std
        self.y_mean, self.y_std = y_mean, y_std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(row["path"]) as data:
            x = np.asarray(data[f"{self.task}_x"], dtype=np.float32)
            y = np.asarray(data[f"{self.task}_y"], dtype=np.float32)
        rng = np.random.default_rng(self.seed + index)
        if self.point_count and len(x) > self.point_count:
            selected = rng.choice(len(x), self.point_count, replace=False)
            x, y = x[selected], y[selected]
        if self.x_mean is not None:
            x = (x - self.x_mean) / self.x_std
        if self.y_mean is not None:
            y = (y - self.y_mean) / self.y_std
        return torch.from_numpy(x[:, :3]), torch.from_numpy(x), torch.from_numpy(y), row["case_id"]


def fit_normalizers(rows: list[dict], task: str, point_count: int, seed: int) -> dict[str, np.ndarray]:
    xs, ys = [], []
    for index, row in enumerate(rows):
        with np.load(row["path"]) as data:
            x = np.asarray(data[f"{task}_x"], dtype=np.float32)
            y = np.asarray(data[f"{task}_y"], dtype=np.float32)
        rng = np.random.default_rng(seed + index)
        selected = rng.choice(len(x), min(point_count, len(x)), replace=False)
        xs.append(x[selected])
        ys.append(y[selected])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    return {"x_mean": x.mean(0), "x_std": np.maximum(x.std(0), 1e-6),
            "y_mean": y.mean(0), "y_std": np.maximum(y.std(0), 1e-6)}


def manifest_rows(config: dict, split: str) -> list[dict]:
    path = Path(config["run_root"]) / "dataset/manifest.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["cases"]
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise RuntimeError(f"No {split} cases in {path}")
    return selected


def make_loader(rows: list[dict], task: str, config: dict, seed: int,
                normalizers: dict, shuffle: bool, full: bool = False) -> DataLoader:
    applied = dict(normalizers)
    applied["x_mean"] = None
    applied["x_std"] = None
    dataset = FlowCases(rows, task, 0 if full else int(config["dataset"]["train_points"]), seed,
                        **applied)
    return DataLoader(dataset, batch_size=int(config["model"]["batch_size"]),
                      shuffle=shuffle, num_workers=0, pin_memory=torch.cuda.is_available())
