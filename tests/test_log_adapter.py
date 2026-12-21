"""#12: with target_transform "log" the adapter returns exp(x·w + b); without it, x·w + b."""
import math

import numpy as np
import pytest
from safetensors.numpy import save_file

from backend.adapters.inference.safetensors_model import SafetensorsLinearModel


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "m.safetensors"
    save_file({"coef": np.array([0.5, 0.25]), "intercept": np.array([1.0])}, str(path))
    return path


X = np.array([2.0, 4.0])  # x·w + b = 1 + 1 + 1 = 3


def test_without_transform_the_output_is_unchanged(weights):
    model = SafetensorsLinearModel()
    model.load(weights)
    assert model.predict(X) == pytest.approx(3.0)


def test_log_transform_returns_exp(weights):
    model = SafetensorsLinearModel(target_transform="log")
    model.load(weights)
    assert model.predict(X) == pytest.approx(math.exp(3.0))


def test_unknown_transform_is_refused():
    with pytest.raises(ValueError):
        SafetensorsLinearModel(target_transform="sqrt")
