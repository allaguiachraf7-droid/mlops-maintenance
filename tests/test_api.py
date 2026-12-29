from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)
SAMPLE = {"type": "M", "air_temperature": 298.1, "process_temperature": 308.6,
          "rotational_speed": 1551, "torque": 42.8, "tool_wear": 0}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    assert 0 <= response.json()["probability"] <= 1


def test_invalid_type():
    assert client.post("/predict", json={**SAMPLE, "type": "X"}).status_code == 422


def test_negative_torque():
    assert client.post("/predict", json={**SAMPLE, "torque": -1}).status_code == 422
