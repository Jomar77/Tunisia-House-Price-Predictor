"""#8: one command rebuilds every artifact from ml/data/data.csv.

Needs the ML dependencies (requirements-ml.txt). CI installs only the runtime and
test dependencies today, so these tests skip there until #15 adds the model gate.
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")
from safetensors.numpy import load_file  # noqa: E402

from ml import train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MODEL = "tunisia_home_prices_model.safetensors"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run1")
    result = train.main(["--out", str(out)])
    assert result == 0
    return out


def test_writes_every_artifact(run):
    for name in ["columns.json", "model_metadata.json", MODEL, "metrics.json"]:
        assert (run / name).is_file(), name


def test_two_runs_give_byte_identical_weights(run, tmp_path):
    assert train.main(["--out", str(tmp_path)]) == 0
    assert (run / MODEL).read_bytes() == (tmp_path / MODEL).read_bytes()
    assert (run / "columns.json").read_bytes() == (tmp_path / "columns.json").read_bytes()


def test_exported_weights_reproduce_sklearn_predictions(run):
    model, x_test = train.fit(train.load_split(train.DATA))[0:2]
    tensors = load_file(str(run / MODEL))
    ours = x_test @ tensors["coef"] + tensors["intercept"][0]
    np.testing.assert_allclose(ours, model.predict(x_test), rtol=0, atol=1e-6)


def test_committed_artifacts_match_a_fresh_run(run):
    # The shipped model must be rebuildable: rerun `python -m ml.train` after any change to ml/.
    committed_w, fresh_w = load_file(str(ARTIFACTS / MODEL)), load_file(str(run / MODEL))
    for name in ["coef", "intercept"]:
        # Not byte-equal across machines: BLAS and library versions move the last few bits.
        np.testing.assert_allclose(committed_w[name], fresh_w[name], rtol=1e-9, atol=0)
    assert json.loads((ARTIFACTS / "columns.json").read_text(encoding="utf-8")) == json.loads(
        (run / "columns.json").read_text(encoding="utf-8")
    )
    committed = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    fresh = json.loads((run / "model_metadata.json").read_text(encoding="utf-8"))
    assert json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8")) == json.loads(
        (run / "metrics.json").read_text(encoding="utf-8")
    )
    for key in ["currency", "n_training_rows", "n_features", "input_ranges", "location_summary", "data_sha256"]:
        assert committed[key] == fresh[key], key


def test_metadata_records_versions_seed_and_data_hash(run):
    meta = json.loads((run / "model_metadata.json").read_text(encoding="utf-8"))
    assert set(meta["package_versions"]) >= {"python", "numpy", "pandas", "scikit-learn"}
    assert meta["random_state"] == train.RANDOM_STATE
    assert len(meta["data_sha256"]) == 64


def test_metrics_are_measured_on_held_out_rows(run):
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    n_test = metrics["test_set"]["n_rows"]
    assert n_test > 0 and metrics["n_train_rows"] > n_test
    assert metrics["test_set"]["n_rows_outside_input_ranges"] >= 0
    for model in metrics["models"].values():
        assert model["overall"]["n_rows"] == n_test
        assert model["overall"]["median_abs_pct_error"] > 0


def test_baseline_is_the_committed_model_and_candidate_is_this_run(run):
    import hashlib

    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert metrics["models"]["baseline"]["weights_sha256"] == sha(ARTIFACTS / MODEL)
    assert metrics["models"]["candidate"]["weights_sha256"] == sha(run / MODEL)


def test_by_location_covers_the_top_training_locations(run):
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    meta = json.loads((run / "model_metadata.json").read_text(encoding="utf-8"))
    top = [t["location"] for t in meta["location_summary"]["top_locations"]]
    by_loc = metrics["models"]["candidate"]["by_location"]
    assert set(by_loc) <= set(top)
    assert sum(s["n_rows"] for s in by_loc.values()) <= metrics["test_set"]["n_rows"]
