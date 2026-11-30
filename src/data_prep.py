from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DATA_PATH = Path("data/raw/telco_churn.csv")
PROCESSED_DIR = Path("data/processed")

TARGET_COL = "Churn"
ID_COL = "customerID"

NUMERIC_COLS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_COLS = [
    "gender",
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

FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def load_and_clean(raw_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw Telco churn CSV and enforce clean schema types."""
    df = pd.read_csv(raw_path)

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # TotalCharges contains blank spaces for tenure=0 customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Map target to binary 0/1
    if not pd.api.types.is_numeric_dtype(df[TARGET_COL]):
        df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().map({"Yes": 1, "No": 0})
    missing_cols = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)

    if missing_cols:
        raise ValueError(f"Missing expected columns: {sorted(missing_cols)}")

    return df[FEATURE_COLS + [TARGET_COL]]


def build_preprocessor() -> ColumnTransformer:
    """Build unfitted preprocessing transformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def run_data_prep(
    raw_path: Path = RAW_DATA_PATH,
    output_dir: Path = PROCESSED_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    """Clean raw data and write stratified train/test splits to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_clean(raw_path)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )

    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    print(f"Saved train ({len(train_df)} rows) and test ({len(test_df)} rows) to {output_dir}")


if __name__ == "__main__":
    run_data_prep()