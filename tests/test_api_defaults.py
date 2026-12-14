from fastapi.testclient import TestClient

from backend.adapters.api import routes
from backend.main import app


class Boom:
    def predict_price(self, **kwargs):
        raise RuntimeError("internal detail /srv/app/secret.txt")


def test_unexpected_error_returns_generic_500():
    app.dependency_overrides[routes.get_predictor] = lambda: Boom()
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/predict",
                json={"area": 150, "rooms": 3, "bathrooms": 2, "age": 5, "location": "Hammamet"},
            )
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 500
    assert resp.json()["detail"] == "Prediction failed"


def test_cors_does_not_allow_credentials():
    with TestClient(app) as client:
        resp = client.options(
            "/api/v1/metadata",
            headers={"Origin": "https://example.com", "Access-Control-Request-Method": "GET"},
        )
    assert "access-control-allow-credentials" not in resp.headers
