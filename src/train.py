"""Model benchmarking, out-of-fold threshold tuning, and artifact serialization."""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    ALL_FEATURES,
    CV_FOLDS,
    MODEL_ARTIFACT_PATH,
    MODEL_DIR,
    RANDOM_STATE,
)
from src.preprocessing import (
    build_preprocessor,
    get_train_test_splits,
    load_and_clean_data,
)


def find_best_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    """Sweep probability thresholds to find the cutoff that maximizes F1-score."""
    thresholds = np.arange(0.20, 0.71, 0.02)
    best_thresh = 0.50
    best_f1 = 0.0

    for thresh in thresholds:
        preds = (y_probs >= thresh).astype(int)
        score = f1_score(y_true, preds)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(np.round(thresh, 2))

    return best_thresh, best_f1


def evaluate_cv_predictions(
    name: str, y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.50
) -> dict:
    """Compute standard binary classification metrics from predicted probabilities."""
    preds = (y_probs >= threshold).astype(int)
    return {
        "model": name,
        "threshold": threshold,
        "roc_auc": round(roc_auc_score(y_true, y_probs), 4),
        "precision": round(precision_score(y_true, preds), 4),
        "recall": round(recall_score(y_true, preds), 4),
        "f1": round(f1_score(y_true, preds), 4),
    }


def main():
    # 1. Load and split data
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test = get_train_test_splits(df)

    # Compute imbalance ratio for XGBoost scale_pos_weight
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 2. Define candidate pipelines
    candidates = {
        "LogisticRegression (Balanced)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost (Weighted)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    # 3. Benchmark models using out-of-fold probabilities
    print("=== 5-Fold Cross-Validation Comparison (Default Threshold = 0.50) ===")
    oof_probs_by_model = {}

    for name, pipeline in candidates.items():
        oof_probs = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        oof_probs_by_model[name] = oof_probs
        metrics = evaluate_cv_predictions(name, y_train.to_numpy(), oof_probs, threshold=0.50)
        print(metrics)

    # 4. Tune probability threshold on the XGBoost model
    xgb_name = "XGBoost (Weighted)"
    xgb_pipeline = candidates[xgb_name]
    best_threshold, best_cv_f1 = find_best_threshold(
        y_train.to_numpy(), oof_probs_by_model[xgb_name]
    )
    print(f"\nOptimal CV Threshold for {xgb_name}: {best_threshold} (CV F1: {best_cv_f1:.4f})")

    # 5. Fit final pipeline on full training set and evaluate once on held-out test set
    xgb_pipeline.fit(X_train, y_train)
    test_probs = xgb_pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)

    print("\n=== Held-Out Test Set Evaluation ===")
    print(f"ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}")
    print(classification_report(y_test, test_preds, target_names=["No Churn", "Churn"]))

    # 6. Save model bundle for FastAPI inference
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": xgb_pipeline,
        "threshold": best_threshold,
        "features": ALL_FEATURES,
        "model_name": xgb_name,
    }
    joblib.dump(artifact, MODEL_ARTIFACT_PATH)
    print(f"Saved trained model bundle to: {MODEL_ARTIFACT_PATH}")


if __name__ == "__main__":
    main()