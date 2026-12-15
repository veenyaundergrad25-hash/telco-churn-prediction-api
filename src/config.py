"""Central configuration for paths, feature definitions, and training parameters."""

from pathlib import Path

# Base project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
MODEL_ARTIFACT_PATH = MODEL_DIR / "churn_pipeline.joblib"

# Reproducibility and splitting
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Target and identifier columns
ID_COL = "customerID"
TARGET_COL = "Churn"

# Feature groups for the Telco Customer Churn dataset
NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES