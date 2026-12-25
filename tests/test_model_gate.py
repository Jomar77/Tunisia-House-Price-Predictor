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


def _gates(failures: list[str]) -> set[str]:
    return {f.split(":")[0] for f in failures}


def _area_index(folder: Path) -> int:
    return json.loads((folder / "columns.json").read_text(encoding="utf-8"))["data_columns"].index("area")


def test_committed_artifacts_pass():
    assert run_gates(ARTIFACTS) == []


def test_export_parity_fails_when_weights_and_columns_disagree(broken):
    _edit_weights(broken, lambda t: t.update(coef=t["coef"][:-1]))
    assert _gates(run_gates(broken)) == {"parity"}


def test_positivity_fails_on_a_price_that_overflows(broken):
    # On the log scale a huge intercept overflows exp to inf, which the API refuses.
    _edit_weights(broken, lambda t: t.update(intercept=np.array([1000.0], dtype=t["intercept"].dtype)))
    assert _gates(run_gates(broken)) == {"positive"}


def test_monotonic_fails_when_price_falls_as_area_grows(broken):
    i = _area_index(broken)

    def flip(t):
        t["coef"][i] = -abs(t["coef"][i])

    _edit_weights(broken, flip)
    assert _gates(run_gates(broken)) == {"monotonic"}


def test_error_gate_fails_when_the_new_model_is_worse(broken):
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    base = metrics["models"]["baseline"]["overall"]["median_abs_pct_error"]
    metrics["models"]["candidate"]["overall"]["median_abs_pct_error"] = base + 0.5
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert _gates(run_gates(broken)) == {"error"}


def test_error_gate_fails_when_metrics_describe_other_weights(broken):
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["candidate"]["weights_sha256"] = "0" * 64
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert _gates(run_gates(broken)) == {"error"}


def _base(tmp_path) -> Path:
    base = tmp_path / "base"
    shutil.copytree(ARTIFACTS, base)
    return base


def test_base_gate_passes_when_the_model_is_unchanged(tmp_path):
    assert run_gates(ARTIFACTS, _base(tmp_path)) == []


def test_base_gate_fails_when_a_retrain_hides_the_model_it_replaced(broken, tmp_path):
    # A second `python -m ml.train` makes the baseline the new model itself.
    base = _base(tmp_path)
    _edit_weights(broken, lambda t: t.update(intercept=t["intercept"] + 0.01))
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["baseline"] = json.loads(json.dumps(metrics["models"]["candidate"]))
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert _gates(run_gates(broken, base)) == {"error"}


def test_base_gate_fails_when_worse_than_the_base_branch(broken, tmp_path):
    base = _base(tmp_path)
    base_metrics = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
    _edit_weights(broken, lambda t: t.update(intercept=t["intercept"] + 0.01))
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["baseline"]["weights_sha256"] = hashlib.sha256((base / WEIGHTS).read_bytes()).hexdigest()
    # A baseline faked to look worse doesn't help: the base branch's own figure counts.
    metrics["models"]["baseline"]["overall"]["median_abs_pct_error"] = 99.0
    metrics["models"]["candidate"]["overall"]["median_abs_pct_error"] = (
        base_metrics["models"]["candidate"]["overall"]["median_abs_pct_error"] + 0.5
    )
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert run_gates(broken, base) == [
        f"error: median error {metrics['models']['candidate']['overall']['median_abs_pct_error']}% is worse than the base branch's "
        f"{base_metrics['models']['candidate']['overall']['median_abs_pct_error']}%"
    ]


def _retrained(broken: Path, base: Path, candidate: float, baseline: float) -> None:
    _edit_weights(broken, lambda t: t.update(intercept=t["intercept"] + 0.01))
    metrics = json.loads((broken / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["baseline"]["weights_sha256"] = hashlib.sha256((base / WEIGHTS).read_bytes()).hexdigest()
    metrics["models"]["baseline"]["overall"]["median_abs_pct_error"] = baseline
    metrics["models"]["candidate"]["overall"]["median_abs_pct_error"] = candidate
    (broken / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_base_gate_fails_when_worse_than_the_base_model_on_the_new_test_rows(broken, tmp_path):
    # New data moves the test rows: beating the base branch's old figure isn't enough
    # when the base model scores better on the rows this PR scores.
    base = _base(tmp_path)
    old = json.loads((base / "metrics.json").read_text(encoding="utf-8"))["models"]["candidate"]["overall"]["median_abs_pct_error"]
    _retrained(broken, base, candidate=old - 0.1, baseline=old - 1.0)
    assert _gates(run_gates(broken, base)) == {"error"}


def test_fresh_gate_fails_when_the_baseline_figures_are_not_real(broken, tmp_path):
    base = _base(tmp_path)
    old = json.loads((base / "metrics.json").read_text(encoding="utf-8"))["models"]["candidate"]["overall"]["median_abs_pct_error"]
    fresh = tmp_path / "fresh"
    shutil.copytree(broken, fresh)
    _retrained(fresh, base, candidate=old - 0.5, baseline=old - 0.2)  # what a real rescoring says
    _retrained(broken, base, candidate=old - 0.5, baseline=old + 5.0)  # what the PR claims
    assert _gates(run_gates(broken, base)) == set()
    assert _gates(run_gates(broken, base, fresh)) == {"error"}
