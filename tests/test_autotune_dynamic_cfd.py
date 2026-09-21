import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "autotune_dynamic_cfd.py"
SPEC = importlib.util.spec_from_file_location("autotune_dynamic_cfd", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


def test_time_block_split_has_buffers_and_no_leakage():
    split = MODULE.time_block_split(200)
    assert len(split["train"]) == 140
    assert len(split["validation"]) == 25
    assert len(split["test"]) == 24
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["validation"]).isdisjoint(split["test"])
    assert split["buffers"] == list(range(140, 145)) + list(range(170, 175))
    assert max(split["test"]) == 198


def test_time_block_split_rejects_short_sequence():
    with pytest.raises(ValueError):
        MODULE.time_block_split(10)
