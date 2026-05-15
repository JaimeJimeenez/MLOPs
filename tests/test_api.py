from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert "status" in response.json()
    assert "model_loaded" in response.json()


def test_generate_invalid_digit():
    response = client.post(
        "/generate",
        json={
            "digit": 15,
            "num_samples": 1,
        },
    )

    assert response.status_code == 422


def test_generate_invalid_num_samples():
    response = client.post(
        "/generate",
        json={
            "digit": 3,
            "num_samples": 1000,
        },
    )

    assert response.status_code == 422