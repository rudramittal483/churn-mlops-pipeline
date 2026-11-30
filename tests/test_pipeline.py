import pandas as pd

from src.data_prep import FEATURE_COLS, TARGET_COL, build_preprocessor, load_and_clean
from src.predict import assign_risk_tier


def test_load_and_clean_parses_blank_total_charges(tmp_path) -> None:
    sample_csv = tmp_path / "sample.csv"
    df = pd.DataFrame(
        [
            {
                "customerID": "0001-TEST",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 45.0,
                "TotalCharges": " ",
                "Churn": "No",
            }
        ]
    )
    df.to_csv(sample_csv, index=False)

    cleaned = load_and_clean(sample_csv)
    assert list(cleaned.columns) == FEATURE_COLS + [TARGET_COL]
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[0, TARGET_COL] == 0


def test_preprocessor_handles_missing_values() -> None:
    df = pd.read_csv("data/processed/train.csv").head(20).copy()
    df.loc[0, "TotalCharges"] = None

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(df[FEATURE_COLS])
    assert transformed.shape[0] == 20
    assert not pd.isna(transformed).any()


def test_assign_risk_tier() -> None:
    assert assign_risk_tier(0.15) == "Low"
    assert assign_risk_tier(0.55) == "Medium"
    assert assign_risk_tier(0.82) == "High"