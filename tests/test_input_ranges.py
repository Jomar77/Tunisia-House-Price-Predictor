"""#4: refuse inputs outside the range the model was trained on.

A linear model extrapolates without limit, so the API only prices inputs inside
the 1st-99th percentile ranges stored in model_metadata.json.
"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.domain.predictor import InputOutOfRange, PricePredictorService

METADATA = json.loads(
    (Path(__file__).resolve().parents[1] / "artifacts" / "model_metadata.json").read_text(encoding="utf-8")
)
FEATURES = ["area", "rooms", "bathrooms", "age"]
BASE = {"area": 150, "rooms": 3, "bathrooms": 2, "age": 5, "location": "Hammamet"}


def _ranges():
    return METADATA["input_ranges"]


def test_metadata_stores_a_range_for_every_numeric_feature():
    ranges = _ranges()
    assert set(ranges) == set(FEATURES)
    for f in FEATURES:
        assert 0 <= ranges[f]["min"] < ranges[f]["max"]


@pytest.fixture(scope="module")
def client():
    from backend.main import app

    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("feature", FEATURES)
@pytest.mark.parametrize("bound", ["min", "max"])
def test_value_on_the_bound_is_priced(client, feature, bound):
    body = {**BASE, feature: _ranges()[feature][bound]}
    resp = client.post("/api/v1/predict", json=body)
    assert resp.status_code == 200, resp.text


@pytest.mark.parametrize("feature", FEATURES)
def test_value_just_above_max_is_refused_naming_the_range(client, feature):
    r = _ranges()[feature]
    resp = client.post("/api/v1/predict", json={**BASE, feature: r["max"] + 0.5})
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert feature in detail
    assert f"{r['min']:g}" in detail and f"{r['max']:g}" in detail


@pytest.mark.parametrize("feature", [f for f in FEATURES if METADATA["input_ranges"][f]["min"] > 0])
def test_value_just_below_min_is_refused_naming_the_range(client, feature):
    r = _ranges()[feature]
    below = r["min"] - 0.5 if r["min"] > 0.5 else r["min"] / 2
    resp = client.post("/api/v1/predict", json={**BASE, feature: below})
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert feature in detail
    assert f"{r['min']:g}" in detail and f"{r['max']:g}" in detail


def test_the_issue_example_gets_no_price(client):
    resp = client.post("/api/v1/predict", json={**BASE, "area": 1_000_000})
    assert resp.status_code == 422
    assert "predicted_price" not in resp.json()


def test_metadata_endpoint_returns_input_ranges(client):
    resp = client.get("/api/v1/metadata")
    assert resp.status_code == 200
    assert resp.json()["input_ranges"] == _ranges()


class _FakeModel:
    def __init__(self):
        self.called = False

    def predict(self, X):
        self.called = True
        return 100_000.0


class _FakeVectorizer:
    feature_columns = ["area", "rooms", "bathrooms", "age", "Hammamet"]

    def vectorize(self, **kwargs):
        return [0.0]


def test_service_refuses_before_asking_the_model():
    model = _FakeModel()
    service = PricePredictorService(
        model, _FakeVectorizer(), metadata={"input_ranges": {"area": {"min": 50, "max": 100}}}
    )
    with pytest.raises(InputOutOfRange, match="50"):
        service.predict_price(area=101, rooms=3, bathrooms=2, age=5, location="Hammamet")
    assert model.called is False


def test_service_without_stored_ranges_still_prices():
    service = PricePredictorService(_FakeModel(), _FakeVectorizer(), metadata={})
    result = service.predict_price(area=10_000, rooms=3, bathrooms=2, age=5, location="Hammamet")
    assert result["predicted_price"] == 100_000.0
