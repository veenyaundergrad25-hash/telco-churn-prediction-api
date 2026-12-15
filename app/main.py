"""FastAPI application serving the serialized Telco Customer Churn pipeline."""

from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import CustomerFeatures, PredictionResponse
from src.config import MODEL_ARTIFACT_PATH

artifact_store: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized model bundle once at startup."""
    if not MODEL_ARTIFACT_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_ARTIFACT_PATH}. Run `python -m src.train` first."
        )
    artifact_store["bundle"] = joblib.load(MODEL_ARTIFACT_PATH)
    yield
    artifact_store.clear()


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Predicts customer churn probability using a calibrated Scikit-Learn + XGBoost pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_risk_tier(prob: float) -> str:
    """Bucket raw probability into actionable business risk tiers."""
    if prob >= 0.65:
        return "High"
    if prob >= 0.35:
        return "Medium"
    return "Low"


@app.get("/health")
def health_check():
    """Verify service readiness and loaded model metadata."""
    bundle = artifact_store.get("bundle")
    return {
        "status": "healthy" if bundle else "uninitialized",
        "model": bundle["model_name"] if bundle else None,
        "threshold": bundle["threshold"] if bundle else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures):
    """Score a single customer record and return churn probability and binary decision."""
    bundle = artifact_store.get("bundle")
    if not bundle:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]
    feature_order = bundle["features"]

    # Convert validated Pydantic input into a single-row DataFrame matching training column order
    input_df = pd.DataFrame([customer.model_dump()])[feature_order]

    prob = float(pipeline.predict_proba(input_df)[0, 1])
    prediction = bool(prob >= threshold)

    return PredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=prediction,
        threshold_used=threshold,
        risk_tier=get_risk_tier(prob),
        model_name=bundle["model_name"],
    )