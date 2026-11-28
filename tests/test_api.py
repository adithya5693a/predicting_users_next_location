"""API validation tests for POST /predict.

Run from the repository root:
    pytest -q tests/test_api.py
"""
from fastapi.testclient import TestClient

from src.api.main import app


def test_predict_rejects_empty_user_id() -> None:
    """An empty user_id must produce HTTP 400.

    Example:
        pytest -q tests/test_api.py::test_predict_rejects_empty_user_id
    """
    client = TestClient(app)
    response = client.post("/predict", json={"user_id": "", "model": "baseline", "k": 5})

    assert response.status_code == 400
    assert "user_id" in response.json()["detail"]


def test_predict_rejects_zero_k() -> None:
    """k=0 must produce HTTP 400.

    Example:
        pytest -q tests/test_api.py::test_predict_rejects_zero_k
    """
    client = TestClient(app)
    response = client.post("/predict", json={"user_id": "user_01", "model": "baseline", "k": 0})

    assert response.status_code == 400
    assert "k" in response.json()["detail"]
