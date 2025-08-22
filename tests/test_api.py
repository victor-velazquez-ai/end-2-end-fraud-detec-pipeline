
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_one():
    payload = {
        "amount": 127.5,
        "time_since_last_tx": 3600,
        "merchant_category": "electronics",
        "country": "US",
        "user_age": 34,
        "device_type": "mobile",
        "num_prev_frauds": 0,
        "chargeback_ratio": 0.02,
        "is_international": 0,
        "tx_hour": 14,
        "tx_dayofweek": 2
    }
    r = client.post("/predict", json=payload)
    # The first request may trigger lazy artifact loading; ensure 200
    assert r.status_code == 200
    data = r.json()
    assert "probability" in data and "prediction" in data and "anomaly_score" in data
