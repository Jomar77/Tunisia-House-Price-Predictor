"""#8: one command rebuilds every artifact from ml/data/data.csv.

Needs the ML dependencies (requirements-ml.txt). CI installs only the runtime and
test dependencies in the backend job, so these skip there; the model job (#15) runs them.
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


def test_the_model_is_fitted_on_log_price_and_says_so(run):
    meta = json.loads((run / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["target_transform"] == "log"
    # Weights on the log scale: the intercept is a log price, nowhere near a euro amount.
    tensors = load_file(str(run / MODEL))
    assert 5 < tensors["intercept"][0] < 20


def test_experiments_compare_without_age_and_boosted_trees(run):
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    names = {e["name"] for e in metrics["experiments"]}
    assert {"ridge_log_without_age", "boosted_trees_log"} <= names
    for e in metrics["experiments"]:
        assert e["overall"]["n_rows"] > 0


def _flat(d):
    """pytest.approx doesn't recurse into nested dicts, so compare flattened copies."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update({f"{k}.{kk}": vv for kk, vv in _flat(v).items()})
        else:
            out[k] = v
    return out


def test_committed_artifacts_match_a_fresh_run(run):
    # The shipped model must be rebuildable: rerun `python -m ml.train` after any change to ml/.
    committed_w, fresh_w = load_file(str(ARTIFACTS / MODEL)), load_file(str(run / MODEL))
    # Compare what the weights predict, not the weights themselves. The location columns are
    # one-hot, so they and the intercept can trade a constant between them with no change to
    # any prediction; GitHub's runners on Python 3.12 land about 1.2e-8 along that direction.
    split = train.load_split()
    x, _ = train.features(split.train, train_columns := json.loads(
        (ARTIFACTS / "columns.json").read_text(encoding="utf-8"))["data_columns"])
    x = x.values.astype(float)

    def predict(w):
        return x @ w["coef"].reshape(-1) + w["intercept"].reshape(-1)[0]

    np.testing.assert_allclose(predict(committed_w), predict(fresh_w), rtol=1e-9, atol=0)
    np.testing.assert_allclose(committed_w["coef"], fresh_w["coef"], rtol=0, atol=1e-6)
    assert len(train_columns) == committed_w["coef"].size
    assert json.loads((ARTIFACTS / "columns.json").read_text(encoding="utf-8")) == json.loads(
        (run / "columns.json").read_text(encoding="utf-8")
    )
    committed = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    fresh = json.loads((run / "model_metadata.json").read_text(encoding="utf-8"))
    committed_m = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    fresh_m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    # The candidate's hash moves with the last bits of its weights, so leave it out. The
    # baseline differs by design: the committed file compares with the model it replaced,
    # a fresh run with the committed one.
    for m in (committed_m, fresh_m):
        m["models"]["candidate"].pop("weights_sha256")
        m["models"].pop("baseline")
    fresh_f, committed_f = _flat(fresh_m), _flat(committed_m)
    assert fresh_f.keys() == committed_f.keys()
    for key, value in committed_f.items():
        if isinstance(value, (int, float)):
            assert fresh_f[key] == pytest.approx(value, rel=1e-6), key
        else:
            assert fresh_f[key] == value, key
    for key in ["currency", "n_training_rows", "n_features", "input_ranges", "location_summary", "data_sha256",
                "target_transform", "price_interval"]:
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
    split = train.load_split()
    ranges = train.input_ranges(split.train)
    scored = split.test_raw[train.in_range(split.test, ranges).values]
    assert set(by_loc) == {loc for loc in top if (scored["location"] == loc).any()}
    assert all(by_loc[loc]["n_rows"] == int((scored["location"] == loc).sum()) for loc in by_loc)


def test_baseline_is_priced_like_the_api_when_its_locations_differ(tmp_path):
    # A model that knows A but not B prices B as "other", as the API's vectorizer does.
    from safetensors.numpy import save_file
    import pandas as pd

    save_file({"coef": np.array([1.0, 0, 0, 0, 100.0, 1000.0]), "intercept": np.array([5.0])},
              str(tmp_path / MODEL))
    (tmp_path / "columns.json").write_text(json.dumps({
        "numeric_features": ["area", "rooms", "bathrooms", "age"],
        "data_columns": ["area", "rooms", "bathrooms", "age", "A", "other"],
    }), encoding="utf-8")
    rows = pd.DataFrame({"area": [50.0, 70.0], "rooms": [2, 3], "bathrooms": [1, 1], "age": [5.0, 5.0],
                         "location": ["A", "B"]})
    pred = train.predict_with(tmp_path / MODEL, tmp_path / "columns.json", rows)
    np.testing.assert_allclose(pred, [50 + 100 + 5, 70 + 1000 + 5])


def test_reference_rows_carry_over_when_the_test_set_is_the_same(tmp_path):
    # #11: offline reference scores (TabPFN) are added by hand to metrics.json; a retrain
    # keeps them while they were measured on the same test rows, and drops them otherwise.
    import shutil

    reference = {"name": "tabpfn_v2", "description": "offline", "overall": {"n_rows": 1}}
    for case, expected in [("same", [reference]), ("other test rows", None), ("other training rows", None)]:
        base = tmp_path / f"base-{case.replace(' ', '-')}"
        shutil.copytree(ARTIFACTS, base)
        metrics = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
        metrics["references"] = [reference]
        if case == "other test rows":
            metrics["test_set"]["rule"] = "some other split"
        if case == "other training rows":
            metrics["n_train_rows"] += 1
        (base / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        out = tmp_path / f"out-{case.replace(' ', '-')}"
        assert train.main(["--baseline", str(base), "--out", str(out)]) == 0
        fresh = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        assert fresh.get("references") == expected, case


def test_location_counts_break_ties_by_name():
    # Ties used to come out of the value sort in a platform-dependent order, so a fresh run
    # on GitHub's runners disagreed with the committed top_locations (Model gate).
    import pandas as pd

    names = [f"Loc {i:02d}" for i in range(40)]
    counts = {n: 2 + i % 3 for i, n in enumerate(names)}
    df = pd.DataFrame({"location": [n for n, c in counts.items() for _ in range(c)]})
    got = train.location_counts(df.sample(frac=1, random_state=1))
    assert list(got.index) == sorted(names, key=lambda n: (-counts[n], n))
