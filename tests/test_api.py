from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_blank_user_id_is_rejected():
    response = client.post("/predict", json={
        "user_id": "   ",
        "model": "baseline",
        "k": 5,
    })
    assert response.status_code == 400


def test_unknown_model_is_rejected():
    response = client.post("/predict", json={
        "user_id": "test-user",
        "model": "unknown",
        "k": 5,
    })
    assert response.status_code == 400


def test_invalid_k_is_rejected():
    response = client.post("/predict", json={
        "user_id": "test-user",
        "model": "baseline",
        "k": 0,
    })
    assert response.status_code == 400
    
