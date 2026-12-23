"""#22: /metadata reports the measured quality of the model it serves, from metrics.json."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import measured_quality

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
METRICS = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
SERVED_SHA = METRICS["models"]["candidate"]["weights_sha256"]


def test_quality_is_the_candidate_model_on_the_held_out_rows():
    q = measured_quality(METRICS, SERVED_SHA)
    assert q["overall"] == METRICS["models"]["candidate"]["overall"]
    baseline = METRICS["models"]["baseline"]
    # A retrain that keeps the same weights has nothing it replaced.
    expected = None if baseline["weights_sha256"] == SERVED_SHA else baseline["overall"]
    assert q["baseline"] == expected
    assert q["n_train_rows"] == METRICS["n_train_rows"]
    assert q["test_rule"] == METRICS["test_set"]["rule"]
    assert q["currency"] == METRICS["currency"]


def test_no_quality_when_metrics_describe_another_model():
    assert measured_quality(METRICS, "0" * 64) is None


def test_no_quality_without_metrics():
    assert measured_quality(None, SERVED_SHA) is None


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    with TestClient(app) as c:
        yield c


def test_metadata_endpoint_returns_the_served_models_quality(client):
    resp = client.get("/api/v1/metadata")
    assert resp.status_code == 200
    assert resp.json()["quality"]["overall"] == METRICS["models"]["candidate"]["overall"]


def test_no_quality_from_malformed_metrics():
    assert measured_quality({"models": {"candidate": {"weights_sha256": SERVED_SHA}}}, SERVED_SHA) is None
    assert measured_quality({"models": []}, SERVED_SHA) is None


def test_no_baseline_when_it_is_the_same_model():
    same = json.loads(json.dumps(METRICS))
    same["models"]["baseline"]["weights_sha256"] = SERVED_SHA
    assert measured_quality(same, SERVED_SHA)["baseline"] is None


def test_quality_reports_how_many_held_out_rows_the_api_would_refuse():
    q = measured_quality(METRICS, SERVED_SHA)
    assert q["n_test_rows_refused"] == METRICS["test_set"]["n_rows_outside_input_ranges"]


def test_no_quality_when_a_figure_is_missing():
    broken = json.loads(json.dumps(METRICS))
    del broken["models"]["candidate"]["overall"]["mae"]
    assert measured_quality(broken, SERVED_SHA) is None
