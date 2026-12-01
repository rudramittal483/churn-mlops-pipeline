# End-to-End Customer Churn MLOps Pipeline

[![CI/CD Pipeline](https://github.com/rudramittal483/churn-mlops-pipeline/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/rudramittal483/churn-mlops-pipeline/actions/workflows/ci-cd.yml)
[![Drift Monitoring](https://github.com/rudramittal483/churn-mlops-pipeline/actions/workflows/drift-monitor.yml/badge.svg)](https://github.com/rudramittal483/churn-mlops-pipeline/actions/workflows/drift-monitor.yml)

Production-ready Machine Learning system for predicting telecom customer churn and assigning actionable retention risk tiers (`Low`, `Medium`, `High`). Built with reproducible data versioning, experiment tracking, containerized FastAPI serving, automated CI/CD, and scheduled drift monitoring.

- **Live Swagger API:** [https://churn-api-latest-ssz5.onrender.com/docs](https://churn-api-latest-ssz5.onrender.com/docs) *(Render free tier spins down after 15 min idle; first request may take ~30s to wake)*
- **Container Image:** `ghcr.io/rudramittal483/churn-api:latest`

## System Architecture

```mermaid
flowchart LR
    A[Telco Churn CSV] -->|DVC + DagsHub| B[Data Prep & Split]
    B --> C[Training: LR vs XGBoost]
    C -->|MLflow Tracking| D[(best_model.joblib)]
    D -->|FastAPI + Pydantic| E[Multi-Stage Docker Image]
    E -->|GitHub Actions CI/CD| F[GHCR]
    F -->|Deploy Hook| G[Render Live HTTPS API]
    D --> H[Evidently Drift Monitor]
    B --> H
```

## Model Benchmark (MLflow Tracked)

| Model | ROC-AUC | PR-AUC | F1 Score | Precision | Recall | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.8413 | 0.6326 | 0.6136 | 0.5043 | 0.7834 | Baseline |
| **XGBoost Classifier** | **0.8421** | **0.6547** | **0.6263** | **0.5254** | **0.7754** | **Deployed** |

XGBoost improved **PR-AUC by +0.0222** and **Precision by +0.0211** over the linear baseline while preserving ~77.5% recall, reducing false churn alerts for retention teams.

## Tech Stack

- **Data & Experimentation:** Python 3.14, Scikit-learn, XGBoost, DVC (DagsHub remote), MLflow
- **Serving & Validation:** FastAPI, Pydantic v2, Uvicorn, Docker (multi-stage `python:3.14-slim`)
- **Quality & CI/CD:** Ruff, Pytest, GitHub Actions, GitHub Container Registry (GHCR), Render
- **Monitoring:** Evidently (`DataDriftPreset`, `DataSummaryPreset`) on scheduled weekly GitHub Actions

## Quickstart (Local)

```bash
# 1. Clone and install dependencies
git clone https://github.com/rudramittal483/churn-mlops-pipeline.git
cd churn-mlops-pipeline
pip install -e ".[dev]"

# 2. Pull versioned data & model (or re-run the DVC pipeline)
dvc pull
# dvc repro

# 3. Run linting & tests
ruff check src api tests
pytest -v

# 4. Launch local inference API
uvicorn api.main:app --reload --port 8000

# 5. Generate Evidently drift reports
python -m src.monitor
```

## Sample API Request

```bash
curl -X POST "https://churn-api-latest-ssz5.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 12, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 79.85, "TotalCharges": 958.20
  }'
```

**Response:**
```json
{
  "churn_probability": 0.8035,
  "churn_prediction": 1,
  "risk_tier": "High"
}
```