import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_prep import FEATURE_COLS, PROCESSED_DIR, TARGET_COL, build_preprocessor

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
EXPERIMENT_NAME = "telco-customer-churn"
REGISTERED_MODEL_NAME = "churn-classifier"


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute binary classification metrics suited for imbalanced churn data."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    return {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
    }


def save_confusion_matrix(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, out_path: Path
) -> None:
    """Render and save a confusion matrix PNG for MLflow artifact logging."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipeline, X_test, y_test, display_labels=["No Churn", "Churn"], cmap="Blues", ax=ax
    )
    ax.set_title(out_path.stem.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_track() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL]

    # Balance ratio for XGBoost on imbalanced churn labels
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    candidates = {
        "logistic_regression": {
            "estimator": LogisticRegression(
                max_iter=1000, class_weight="balanced", C=1.0, random_state=42
            ),
            "params": {"model_type": "logistic_regression", "C": 1.0, "class_weight": "balanced"},
        },
        "xgboost": {
            "estimator": XGBClassifier(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=42,
            ),
            "params": {
                "model_type": "xgboost",
                "n_estimators": 250,
                "max_depth": 4,
                "learning_rate": 0.05,
                "scale_pos_weight": round(pos_weight, 3),
            },
        },
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    best_pr_auc = -1.0
    best_name = ""
    best_pipeline = None
    best_metrics: dict[str, float] = {}
    best_model_uri = ""

    for run_name, config in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", config["estimator"]),
            ]
        )

        with mlflow.start_run(run_name=run_name):
            pipeline.fit(X_train, y_train)
            metrics = evaluate_model(pipeline, X_test, y_test)

            mlflow.log_params(config["params"])
            mlflow.log_metrics(metrics)

            cm_path = REPORTS_DIR / f"cm_{run_name}.png"
            save_confusion_matrix(pipeline, X_test, y_test, cm_path)
            mlflow.log_artifact(str(cm_path), artifact_path="plots")

            signature = infer_signature(X_train.head(5), pipeline.predict_proba(X_train.head(5)))
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=X_train.head(5),
                serialization_format="cloudpickle",
            )

            print(
                f"[{run_name}] ROC-AUC: {metrics['roc_auc']:.4f} | "
                f"PR-AUC: {metrics['pr_auc']:.4f} | F1: {metrics['f1']:.4f}"
            )

            # Select best model by PR-AUC (more informative than accuracy on imbalanced churn)
            if metrics["pr_auc"] > best_pr_auc:
                best_pr_auc = metrics["pr_auc"]
                best_name = run_name
                best_pipeline = pipeline
                best_metrics = metrics
                best_model_uri = model_info.model_uri

    # Register winning model in MLflow Model Registry & export for container serving
    mlflow.register_model(model_uri=best_model_uri, name=REGISTERED_MODEL_NAME)
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")

    summary = {"best_model": best_name, **best_metrics}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nRegistered '{best_name}' as '{REGISTERED_MODEL_NAME}' (PR-AUC: {best_pr_auc:.4f})")


if __name__ == "__main__":
    train_and_track()