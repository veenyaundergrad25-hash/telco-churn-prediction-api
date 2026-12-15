"""Automated integration tests for the Customer Churn FastAPI service."""

from fastapi.testclient import TestClient

from app.main import app


VALID_CUSTOMER_PAYLOAD = {
    "tenure": 12,
    "MonthlyCharges": 79.85,
    "TotalCharges": 958.20,
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


def test_health_endpoint():
    """Verify GET /health loads the model bundle and returns healthy status."""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "healthy"
        assert data["model"] == "XGBoost (Weighted)"
        assert 0.0 < data["threshold"] < 1.0


def test_predict_valid_customer():
    """Verify POST /predict returns a well-formed probability, decision, and risk tier."""
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_CUSTOMER_PAYLOAD)
        assert response.status_code == 200

        data = response.json()
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert isinstance(data["churn_prediction"], bool)
        assert data["risk_tier"] in {"Low", "Medium", "High"}
        assert data["churn_prediction"] is (data["churn_probability"] >= data["threshold_used"])


def test_predict_high_vs_low_risk_profiles():
    """Sanity-check that a month-to-month new user scores higher risk than a long-term contract user."""
    high_risk = {
        **VALID_CUSTOMER_PAYLOAD,
        "tenure": 1,
        "Contract": "Month-to-month",
        "MonthlyCharges": 95.0,
        "TotalCharges": 95.0,
    }
    low_risk = {
        **VALID_CUSTOMER_PAYLOAD,
        "tenure": 60,
        "Contract": "Two year",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "MonthlyCharges": 55.0,
        "TotalCharges": 3300.0,
    }

    with TestClient(app) as client:
        high_prob = client.post("/predict", json=high_risk).json()["churn_probability"]
        low_prob = client.post("/predict", json=low_risk).json()["churn_probability"]
        assert high_prob > low_prob


def test_predict_invalid_input_returns_422():
    """Verify Pydantic schema validation rejects negative tenure and unknown categories."""
    bad_payload = {
        **VALID_CUSTOMER_PAYLOAD,
        "tenure": -5,                 # Violates ge=0 constraint
        "Contract": "Five year",      # Violates Literal allowed values
    }

    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)
        assert response.status_code == 422