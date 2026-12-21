"""#13: every estimate comes with a 90% price range."""
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.domain.predictor import PricePredictorService
from backend.domain.vectorizer import FeatureVectorizer
from backend.main import app

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
METADATA = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
COLUMNS = json.loads((ARTIFACTS / "columns.json").read_text(encoding="utf-8"))
BODY = {"area": 150, "rooms": 3, "bathrooms": 2, "age": 5, "location": "Hammamet"}


class FixedModel:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return self.value


def _service(value, interval):
    vectorizer = FeatureVectorizer(COLUMNS["data_columns"], COLUMNS["numeric_features"])
    meta = {**METADATA, "price_interval": interval}
    return PricePredictorService(FixedModel(value), vectorizer, meta)


def test_range_is_the_estimate_times_the_stored_log_residual_quantiles():
    interval = {"coverage": 0.9, "log_residual_low": -0.5, "log_residual_high": 0.4}
    result = _service(100_000.0, interval).predict_price(150, 3, 2, 5, "Hammamet")
    assert result["price_low"] == pytest.approx(100_000 * math.exp(-0.5))
    assert result["price_high"] == pytest.approx(100_000 * math.exp(0.4))
    assert result["price_low"] < result["predicted_price"] < result["price_high"]


def test_no_stored_interval_means_no_range():
    meta = {k: v for k, v in METADATA.items() if k != "price_interval"}
    vectorizer = FeatureVectorizer(COLUMNS["data_columns"], COLUMNS["numeric_features"])
    result = PricePredictorService(FixedModel(100_000.0), vectorizer, meta).predict_price(150, 3, 2, 5, "Hammamet")
    assert result["price_low"] is None and result["price_high"] is None


def test_shipped_interval_straddles_zero_so_it_contains_the_estimate():
    interval = METADATA["price_interval"]
    assert interval["coverage"] == 0.9
    assert interval["log_residual_low"] < 0 < interval["log_residual_high"]


def test_api_returns_the_range_with_every_estimate():
    with TestClient(app) as client:
        resp = client.post("/api/v1/predict", json=BODY)
    assert resp.status_code == 200
    body = resp.json()
    assert body["price_low"] < body["predicted_price"] < body["price_high"]


def test_measured_coverage_on_the_test_set_is_near_90_pct():
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    interval = metrics["interval"]
    assert interval["target_coverage"] == 0.9
    assert 0.87 <= interval["overall"]["coverage"] <= 0.93
    assert interval["overall"]["n_rows"] == metrics["test_set"]["n_rows"]
    for loc, s in interval["by_location"].items():
        assert 0 <= s["coverage"] <= 1 and s["n_rows"] > 0, loc
