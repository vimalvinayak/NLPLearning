"""API tests: call the endpoints without starting uvicorn."""
import pytest
from fastapi.testclient import TestClient

from src.api.app import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_predict_valid_review(client):
    response = client.post("/predict", json={"text": "Terrible product, waste of money"})
    assert response.status_code == 200
    assert set(response.json()) == {"sentiment", "confidence"}


@pytest.mark.parametrize("payload", [
    {"text": ""},            # empty
    {},                      # missing field
    {"text": "a" * 5001},    # too long
])
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422