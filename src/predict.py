from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_prep import FEATURE_COLS

DEFAULT_MODEL_PATH = Path("models/best_model.joblib")


def assign_risk_tier(probability: float) -> str:
    """Bucket churn probability into actionable retention tiers."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.40:
        return "Medium"
    return "Low"


class ChurnPredictor:
    """Wrapper around the trained sklearn/XGBoost inference pipeline."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline: Pipeline | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {self.model_path}")
        self.pipeline = joblib.load(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def predict_one(self, features: dict[str, Any]) -> dict[str, Any]:
        if self.pipeline is None:
            raise RuntimeError("Model is not loaded. Call load() before predicting.")

        df = pd.DataFrame([features])[FEATURE_COLS]
        proba = float(self.pipeline.predict_proba(df)[0, 1])
        pred = int(proba >= 0.5)

        return {
            "churn_probability": round(proba, 4),
            "churn_prediction": pred,
            "risk_tier": assign_risk_tier(proba),
        }