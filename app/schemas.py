"""Pydantic request and response schemas for the Customer Churn API."""

from typing import Literal
from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Expected input payload matching ALL_FEATURES in src/config.py."""

    tenure: int = Field(..., ge=0, le=120, examples=[12])
    MonthlyCharges: float = Field(..., gt=0, examples=[79.85])
    TotalCharges: float = Field(..., ge=0, examples=[958.20])
    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    SeniorCitizen: Literal["Yes", "No"] = Field(..., examples=["No"])
    Partner: Literal["Yes", "No"] = Field(..., examples=["No"])
    Dependents: Literal["Yes", "No"] = Field(..., examples=["No"])
    PhoneService: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., examples=["Month-to-month"]
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])


class PredictionResponse(BaseModel):
    """Structured prediction returned by POST /predict."""

    churn_probability: float
    churn_prediction: bool
    threshold_used: float
    risk_tier: Literal["Low", "Medium", "High"]
    model_name: str