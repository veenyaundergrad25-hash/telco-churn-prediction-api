"""Data loading, cleaning, splitting, and scikit-learn preprocessing pipeline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COL,
    TEST_SIZE,
)


def load_and_clean_data(csv_path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw Telco CSV, coerce numeric types, and map target labels to binary."""
    df = pd.read_csv(csv_path)

    # Drop unique identifier column if present
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # TotalCharges contains blank spaces (" ") for new customers with 0 tenure
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Ensure SeniorCitizen is treated consistently as a categorical indicator ("Yes"/"No")
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

    # Map target variable ("Yes" -> 1, "No" -> 0)
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})

    # Keep only expected feature columns + target in consistent order
    return df[ALL_FEATURES + [TARGET_COL]]


def get_train_test_splits(df: pd.DataFrame):
    """Create a stratified train/test split to preserve churn class proportions."""
    X = df[ALL_FEATURES]
    y = df[TARGET_COL]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Construct an unfitted ColumnTransformer for numeric and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )