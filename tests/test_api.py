"""
Tests the actual FastAPI app object in-process via TestClient — no need for
a running server for these, since TestClient drives the ASGI app directly.
The full real-HTTP path is separately exercised by
scripts/simulate_production_traffic.py against a live server; these tests
are the fast, CI-friendly check that runs on every push.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID_PAYLOAD = {
    "tenure_months": 12,
    "contract_type": "month_to_month",
    "monthly_charges": 80,
    "total_charges": 960,
    "num_support_tickets": 1,
    "has_addon": 1,
    "avg_usage_hours": 45,
    "payment_delay_days": 0,
}


@pytest.fixture
def client():
    with TestClient(app) as c:  # context manager triggers startup/shutdown events
        yield c


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_returns_valid_schema(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert "model_version" in body


def test_predict_high_risk_profile_scores_higher_than_low_risk_profile(client):
    """Not just 'does it return a number' — does it return a number that
    moves in the right direction for an obviously riskier customer."""
    low_risk = {**VALID_PAYLOAD, "tenure_months": 60, "contract_type": "two_year",
                "num_support_tickets": 0, "payment_delay_days": 0}
    high_risk = {**VALID_PAYLOAD, "tenure_months": 1, "contract_type": "month_to_month",
                 "num_support_tickets": 6, "payment_delay_days": 20}

    low_score = client.post("/predict", json=low_risk).json()["churn_probability"]
    high_score = client.post("/predict", json=high_risk).json()["churn_probability"]
    assert high_score > low_score


def test_predict_rejects_invalid_contract_type(client):
    bad_payload = {**VALID_PAYLOAD, "contract_type": "lifetime_deal"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in VALID_PAYLOAD.items() if k != "monthly_charges"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_rejects_negative_tenure(client):
    bad_payload = {**VALID_PAYLOAD, "tenure_months": -5}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
