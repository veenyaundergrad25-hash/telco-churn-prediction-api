# Telco Customer Churn Prediction API

An end-to-end Machine Learning project that predicts customer churn using Logistic Regression and XGBoost, with a REST API built using FastAPI.

## Project Overview

This project uses customer account and service information to estimate the likelihood of a customer discontinuing their subscription.

The trained model is deployed through a FastAPI application, allowing users to submit customer details and receive churn predictions.

## Tech Stack

- Python
- Pandas
- Scikit-learn
- XGBoost
- FastAPI
- Pydantic
- Joblib

## Model Performance

The models were evaluated using stratified 5-fold cross-validation.

| Model | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8455 | 0.5173 | 0.8013 | 0.6287 |
| XGBoost | 0.8464 | 0.5343 | 0.7873 | 0.6366 |

**Held-out test performance (XGBoost):**
- ROC-AUC: 0.8441
- Churn precision: 0.53
- Churn recall: 0.79
- Churn F1-score: 0.63

## API Features

- Predicts customer churn probability.
- Returns a binary churn prediction.
- Classifies customers into Low, Medium, and High risk tiers.
- Provides a health-check endpoint.
- Uses Pydantic for input validation.

## Project Structure

```text
PYTHON/
├── app/
│   ├── main.py
│   └── schemas.py
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   └── train.py
├── models/
│   └── churn_pipeline.joblib
├── tests/
│   └── test_api.py
├── data/
│   └── raw/
├── .gitignore
├── requirements.txt
└── README.md
```

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/veenyaundergrad25-hash/telco-churn-prediction-api.git
cd telco-churn-prediction-api
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the API

```bash
python -m uvicorn app.main:app --reload
```

### 4. Access the API documentation

Open:

```text
http://127.0.0.1:8000/docs
```

## Author

GitHub: [@veenyaundergrad25-hash](https://github.com/veenyaundergrad25-hash)