import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.adapters.api import routes
from backend.domain.predictor import EstimateOutOfRange, InputOutOfRange, PricePredictorService
from backend.domain.vectorizer import FeatureVectorizer
from backend.main import app

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
METADATA = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
COLUMNS = json.loads((ARTIFACTS / "columns.json").read_text(encoding="utf-8"))
BODY = {"area": 150, "rooms": 3, "bathrooms": 2, "age": 5, "location": "Hammamet"}


class FixedModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, X: np.ndarray) -> float:
        return self.value


def _service(value: float) -> PricePredictorService:
    vectorizer = FeatureVectorizer(COLUMNS["data_columns"], COLUMNS["numeric_features"])
    return PricePredictorService(FixedModel(value), vectorizer, METADATA)


def test_predict_and_metadata_report_the_metadata_currency():
    with TestClient(app) as client:
        predict = client.post("/api/v1/predict", json=BODY)
        metadata = client.get("/api/v1/metadata")
    assert predict.status_code == 200
    assert metadata.status_code == 200
    assert predict.json()["currency"] == METADATA["currency"]
    assert metadata.json()["currency"] == METADATA["currency"]


def test_known_location_is_reported_as_matched():
    with TestClient(app) as client:
        data = client.post("/api/v1/predict", json=BODY).json()
    assert data["location_matched"] is True
    assert data["location_used"] == "Hammamet"


def test_unknown_location_is_reported_as_other():
    with TestClient(app) as client:
        data = client.post("/api/v1/predict", json={**BODY, "location": "Hamamet"}).json()
    assert data["location_matched"] is False
    assert data["location_used"] == "other"


@pytest.mark.parametrize("value", [-1.0, 0.0, float("nan"), float("inf")])
def test_impossible_estimate_returns_422(value):
    app.dependency_overrides[routes.get_predictor] = lambda: _service(value)
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/predict", json=BODY)
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 422
    assert "outside what the model can estimate" in resp.json()["detail"]


def test_every_location_gives_a_positive_price_or_refuses():
    """Real artifacts: an estimate is either a positive price or a refusal (422).

    Since #4 an input outside the trained range is refused before the model runs.
    """
    import backend.main as main

    locations = [c for c in COLUMNS["data_columns"] if c not in COLUMNS["numeric_features"]]
    with TestClient(app):
        service = main.predictor_service
        for location in locations:
            for area in (40, 150, 600):
                for rooms in (1, 4, 10):
                    for bathrooms in (1, 3):
                        for age in (0, 30, 85):
                            try:
                                price = service.predict_price(area, rooms, bathrooms, age, location)["predicted_price"]
                            except (InputOutOfRange, EstimateOutOfRange):
                                continue
                            assert math.isfinite(price) and price > 0


def test_readiness_is_503_until_the_model_is_loaded():
    import backend.main as main

    with TestClient(app) as client:
        saved, main.predictor_service = main.predictor_service, None
        try:
            resp = client.get("/api/v1/health")
        finally:
            main.predictor_service = saved
    assert resp.status_code == 503


def test_decomposed_accents_still_match_the_location():
    # macOS and iOS keyboards can send "Kélibia" as "e" plus a combining accent (NFD).
    decomposed = unicodedata.normalize("NFD", "Kélibia")
    assert decomposed != "Kélibia"
    with TestClient(app) as client:
        data = client.post("/api/v1/predict", json={**BODY, "location": decomposed}).json()
    assert data["location_matched"] is True
    assert data["location_used"] == "Kélibia"
