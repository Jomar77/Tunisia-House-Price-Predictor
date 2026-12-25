"""#15: the model gate fails on each kind of broken artifact and passes on the committed ones."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from ml.gate import run_gates

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
WEIGHTS = "tunisia_home_prices_model.safetensors"


@pytest.fixture
def broken(tmp_path):
    shutil.copytree(ARTIFACTS, tmp_path / "a")
    return tmp_path / "a"


def _edit_weights(folder: Path, edit) -> None:
    tensors = {k: np.array(v) for k, v in load_file(str(folder / WEIGHTS)).items()}
    edit(tensors)
    save_file(tensors, str(folder / WEIGHTS))
    # Keep metrics pointing at the edited weights, so only the gate under test trips.
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["candidate"]["weights_sha256"] = hashlib.sha256((folder / WEIGHTS).read_bytes()).hexdigest()
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def _area_index(folder: Path) -> int:
    return json.loads((folder / "columns.json").read_text(encoding="utf-8"))["data_columns"].index("area")


def test_committed_artifacts_pass():
    assert run_gates(ARTIFACTS) == []


def test_export_parity_fails_when_weights_and_columns_disagree(broken):
    _edit_weights(broken, lambda t: t.update(coef=t["coef"][:-1]))
    assert any(f.startswith("parity") for f in run_gates(broken))


def test_positivity_fails_on_a_price_that_overflows(broken):
    # On the log scale a huge intercept overflows exp to inf, which the API refuses.
    _edit_weights(broken, lambda t: t.update(intercept=np.array([1000.0], dtype=t["intercept"].dtype)))
    assert any(f.startswith("positive") for f in run_gates(broken))


def test_monotonic_fails_when_price_falls_as_area_grows(broken):
    i = _area_index(broken)

    def flip(t):
        t["coef"][i] = -abs(t["coef"][i])

    _edit_weights(broken, flip)
    assert any(f.startswith("monotonic") for f in run_gates(broken))


def test_error_gate_fails_when_the_new_model_is_worse(broken):
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    base = metrics["models"]["baseline"]["overall"]["median_abs_pct_error"]
    metrics["models"]["candidate"]["overall"]["median_abs_pct_error"] = base + 0.5
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert any(f.startswith("error") for f in run_gates(broken))


def test_error_gate_fails_when_metrics_describe_other_weights(broken):
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["candidate"]["weights_sha256"] = "0" * 64
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert any(f.startswith("error") for f in run_gates(broken))
