"""FAH as the hand estimator: what it refuses before FAH loads its models."""
import sys
import types

import pytest

from rtcosmik.hands.fah import FAHEstimator


def test_without_its_tensorrt_engines_fah_is_refused(tmp_path, monkeypatch):
    # It would otherwise run, several times slower, without saying so.
    fah = types.ModuleType("fah")
    fah.load = lambda *args, **kwargs: pytest.fail("FAH loaded without its engines")
    monkeypatch.setitem(sys.modules, "fah", fah)

    with pytest.raises(FileNotFoundError, match=r"fah-s-pose-fp16\.engine is not in .*weights/trt"):
        FAHEstimator(str(tmp_path))
