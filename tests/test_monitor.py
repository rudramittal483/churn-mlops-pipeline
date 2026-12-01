import pandas as pd

from src.monitor import simulate_production_drift


def test_simulate_production_drift_increases_monthly_charges() -> None:
    df = pd.read_csv("data/processed/test.csv").head(50)
    drifted = simulate_production_drift(df, seed=42)

    assert len(drifted) == len(df)
    assert drifted["MonthlyCharges"].mean() > df["MonthlyCharges"].mean()
    assert drifted["tenure"].mean() < df["tenure"].mean()