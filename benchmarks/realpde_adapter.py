from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


@dataclass(frozen=True)
class BenchmarkSequence:
    """Canonical sequence contract used by the dynamic models.

    ``state`` is [T,N,C], ``points`` is [N,3], and ``boundary`` is [T-1,N,B].
    The adapter deliberately does not claim that an arbitrary public dataset is
    CFD-equivalent; it only makes the tensor contract explicit.
    """

    points: np.ndarray
    state: np.ndarray
    boundary: np.ndarray
    static_fx: np.ndarray
    times: np.ndarray
    source: str

    @property
    def transitions(self) -> int:
        return int(self.state.shape[0] - 1)

    def validate(self) -> None:
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(f"points must be [N,3], got {self.points.shape}")
        if self.state.ndim != 3 or self.state.shape[0] < 2:
            raise ValueError(f"state must be [T,N,C] with T>=2, got {self.state.shape}")
        t, n, _ = self.state.shape
        if self.points.shape[0] != n:
            raise ValueError("points and state have different point counts")
        if self.boundary.shape[:2] != (t - 1, n):
            raise ValueError("boundary must have shape [T-1,N,B]")
        if self.static_fx.shape[:2] not in ((t, n), (1, n)):
            raise ValueError("static_fx must have shape [T,N,F] or [1,N,F]")
        if self.times.shape != (t,) or not np.all(np.diff(self.times) > 0):
            raise ValueError("times must be strictly increasing with shape [T]")
        for name, value in self.__dict__.items():
            if isinstance(value, np.ndarray) and not np.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")


def _first(handle: h5py.File, names: tuple[str, ...]) -> np.ndarray:
    for name in names:
        if name in handle:
            return np.asarray(handle[name])
    raise KeyError(f"none of the datasets exist: {names}")


def load_hdf5(path: str | Path, *, source: str = "unknown") -> BenchmarkSequence:
    """Load common RealPDE/PDEBench-style HDF5 names into the local contract.

    This is intentionally conservative: dimensions are checked, and no
    interpolation or artificial boundary information is invented.
    """
    with h5py.File(path, "r") as handle:
        points = _first(handle, ("points", "coords", "mesh_pos", "x"))
        state = _first(handle, ("state", "fields", "data", "velocity_pressure"))
        times = _first(handle, ("times", "time", "t"))
        if state.ndim == 4 and state.shape[0] == 1:
            state = state[0]
        if state.ndim != 3:
            raise ValueError(f"state must be [T,N,C], got {state.shape}")
        boundary = np.asarray(handle["boundary_feat"]) if "boundary_feat" in handle else np.zeros(
            (state.shape[0] - 1, state.shape[1], 1), dtype=np.float32
        )
        static_fx = np.asarray(handle["static_fx"]) if "static_fx" in handle else np.asarray(points)[None]
    sequence = BenchmarkSequence(
        points=np.asarray(points, dtype=np.float32),
        state=np.asarray(state, dtype=np.float32),
        boundary=np.asarray(boundary, dtype=np.float32),
        static_fx=np.asarray(static_fx, dtype=np.float32),
        times=np.asarray(times, dtype=np.float64).reshape(-1),
        source=source,
    )
    sequence.validate()
    return sequence


def write_contract(path: str | Path, sequence: BenchmarkSequence) -> None:
    sequence.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("points", data=sequence.points, compression="gzip")
        handle.create_dataset("state", data=sequence.state, compression="gzip")
        handle.create_dataset("boundary_feat", data=sequence.boundary, compression="gzip")
        handle.create_dataset("static_fx", data=sequence.static_fx, compression="gzip")
        handle.create_dataset("times", data=sequence.times)
        handle.attrs["source"] = sequence.source
        handle.attrs["contract"] = "points[N,3], state[T,N,C], boundary_feat[T-1,N,B]"
