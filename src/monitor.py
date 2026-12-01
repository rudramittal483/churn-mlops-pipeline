from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.data_prep import FEATURE_COLS

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/best_model.joblib")
REPORTS_DIR = Path("reports")


def add_predictions(df: pd.DataFrame, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    """Attach predicted churn probabilities for prediction-drift monitoring."""
    pipeline = joblib.load(model_path)
    scored = df[FEATURE_COLS].copy()
    scored["churn_probability"] = pipeline.predict_proba(scored[FEATURE_COLS])[:, 1]
    return scored


def simulate_production_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Simulate a realistic telco price hike and shift toward short-term plans."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    drifted["MonthlyCharges"] = (drifted["MonthlyCharges"] * 1.25).clip(upper=500.0)
    drifted["tenure"] = np.maximum(0, drifted["tenure"] - rng.integers(3, 12, size=len(drifted)))
    drifted["TotalCharges"] = (drifted["MonthlyCharges"] * drifted["tenure"]).round(2)

    flip_mask = rng.random(len(drifted)) < 0.45
    drifted.loc[flip_mask, "Contract"] = "Month-to-month"
    drifted.loc[flip_mask, "PaymentMethod"] = "Electronic check"
    return drifted


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    html_output: Path,
    json_output: Path,
) -> None:
    """Run Evidently DataDrift + DataSummary presets and export HTML/JSON."""
    html_output.parent.mkdir(parents=True, exist_ok=True)
    report = Report(
        metrics=[DataDriftPreset(), DataSummaryPreset()],
        include_tests=True,
    )
    snapshot = report.run(current_data=current_df, reference_data=reference_df)
    snapshot.save_html(str(html_output))
    snapshot.save_json(str(json_output))


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    ref_scored = add_predictions(train_df)
    test_scored = add_predictions(test_df)

    drifted_raw = simulate_production_drift(test_df)
    drifted_scored = add_predictions(drifted_raw)

    generate_drift_report(
        reference_df=ref_scored,
        current_df=test_scored,
        html_output=REPORTS_DIR / "drift_baseline.html",
        json_output=REPORTS_DIR / "drift_baseline.json",
    )
    generate_drift_report(
        reference_df=ref_scored,
        current_df=drifted_scored,
        html_output=REPORTS_DIR / "drift_simulated.html",
        json_output=REPORTS_DIR / "drift_simulated.json",
    )
    print(f"Drift reports saved to {REPORTS_DIR.resolve()}")


if __name__ == "__main__":
    main()