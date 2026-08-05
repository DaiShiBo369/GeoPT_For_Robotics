import h5py
import numpy as np

from benchmarks.realpde_adapter import load_hdf5


def test_hdf5_adapter_accepts_canonical_contract(tmp_path):
    path = tmp_path / "sample.h5"
    with h5py.File(path, "w") as handle:
        handle["points"] = np.zeros((4, 3), dtype=np.float32)
        handle["state"] = np.zeros((3, 4, 4), dtype=np.float32)
        handle["boundary_feat"] = np.zeros((2, 4, 8), dtype=np.float32)
        handle["static_fx"] = np.zeros((3, 4, 11), dtype=np.float32)
        handle["times"] = np.arange(3, dtype=np.float64)
    sequence = load_hdf5(path, source="test")
    assert sequence.transitions == 2
    assert sequence.state.shape == (3, 4, 4)


def test_hdf5_adapter_rejects_non_monotonic_time(tmp_path):
    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as handle:
        handle["points"] = np.zeros((2, 3), dtype=np.float32)
        handle["state"] = np.zeros((2, 2, 4), dtype=np.float32)
        handle["times"] = np.array([0.0, 0.0])
    try:
        load_hdf5(path)
    except ValueError as error:
        assert "strictly increasing" in str(error)
    else:
        raise AssertionError("non-monotonic times must be rejected")
