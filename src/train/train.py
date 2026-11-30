"""Train candidate failure classifiers, track runs in MLflow, and register the best model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURE_COLUMNS = ["temperature_c", "vibration_mm_s", "current_a"]
TARGET_COLUMN = "failure"


def load_dataset(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load sensor features and binary target from a CSV file.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        Tuple of (features_df, target_series).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing_cols)}")

    features = df[FEATURE_COLUMNS].astype(np.float64)
    target = df[TARGET_COLUMN].astype(int)
    return features, target


def build_candidate_models(
    scale_pos_weight: float,
    seed: int = 42,
) -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    """Define candidate models and their hyperparameter dictionaries for MLflow logging.

    Args:
        scale_pos_weight: Ratio of negative to positive classes for XGBoost balancing.
        seed: Random seed for reproducibility.

    Returns:
        Mapping of model_key -> (estimator, params_dict).
    """
    lr_params = {
        "model_family": "LogisticRegression",
        "C": 1.0,
        "max_iter": 1000,
        "class_weight": "balanced",
    }
    lr_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=lr_params["C"],
                    max_iter=lr_params["max_iter"],
                    class_weight=lr_params["class_weight"],
                    random_state=seed,
                ),
            ),
        ]
    )

    rf_params = {
        "model_family": "RandomForestClassifier",
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_leaf": 5,
        "class_weight": "balanced_subsample",
    }
    rf_model = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        class_weight=rf_params["class_weight"],
        random_state=seed,
        n_jobs=-1,
    )

    xgb_params = {
        "model_family": "XGBClassifier",
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "eval_metric": "logloss",
    }
    xgb_model = XGBClassifier(
        n_estimators=xgb_params["n_estimators"],
        max_depth=xgb_params["max_depth"],
        learning_rate=xgb_params["learning_rate"],
        subsample=xgb_params["subsample"],
        colsample_bytree=xgb_params["colsample_bytree"],
        scale_pos_weight=xgb_params["scale_pos_weight"],
        eval_metric=xgb_params["eval_metric"],
        random_state=seed,
        n_jobs=-1,
    )

    return {
        "logistic_regression": (lr_pipeline, lr_params),
        "random_forest": (rf_model, rf_params),
        "xgboost": (xgb_model, xgb_params),
    }


def compute_metrics(
    y_true: pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute F1-score and ROC-AUC from ground truth labels and positive probabilities.

    Args:
        y_true: Ground truth binary labels.
        y_proba: Predicted probability for class 1 (failure).
        threshold: Probability cutoff for converting probabilities to binary predictions.

    Returns:
        Dictionary of evaluation metrics.
    """
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def run_training_pipeline(
    train_path: Path,
    test_path: Path,
    tracking_uri: str,
    experiment_name: str,
    registered_model_name: str,
    seed: int = 42,
) -> Tuple[str, float]:
    """Train all candidate models, log to MLflow, and register the top performer.

    Args:
        train_path: Path to training CSV.
        test_path: Path to production test CSV.
        tracking_uri: Local MLflow SQLite tracking URI.
        experiment_name: MLflow experiment name.
        registered_model_name: Name in the MLflow Model Registry.
        seed: Random seed.

    Returns:
        Tuple of (best_run_id, best_val_f1).
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    x_full, y_full = load_dataset(train_path)
    x_test, y_test = load_dataset(test_path)

    x_train, x_val, y_train, y_val = train_test_split(
        x_full,
        y_full,
        test_size=0.2,
        stratify=y_full,
        random_state=seed,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    candidates = build_candidate_models(scale_pos_weight=scale_pos_weight, seed=seed)
    input_example = x_train.head(5)

    best_run_id: str = ""
    best_model_key: str = ""
    best_val_f1: float = -1.0
    best_val_auc: float = -1.0

    for model_key, (estimator, params) in candidates.items():
        with mlflow.start_run(run_name=model_key) as run:
            estimator.fit(x_train, y_train)

            val_proba = estimator.predict_proba(x_val)[:, 1]
            test_proba = estimator.predict_proba(x_test)[:, 1]

            val_metrics = compute_metrics(y_val, val_proba)
            test_metrics = compute_metrics(y_test, test_proba)

            signature = infer_signature(x_train, estimator.predict_proba(x_train)[:, 1])

            mlflow.log_params(params)
            mlflow.log_metric("val_f1", val_metrics["f1"])
            mlflow.log_metric("val_roc_auc", val_metrics["roc_auc"])
            mlflow.log_metric("test_prod_f1", test_metrics["f1"])
            mlflow.log_metric("test_prod_roc_auc", test_metrics["roc_auc"])

            if model_key == "xgboost":
                mlflow.xgboost.log_model(
                    xgb_model=estimator,
                    name="model",
                    signature=signature,
                    input_example=input_example,
                )
            else:
                mlflow.sklearn.log_model(
                    sk_model=estimator,
                    name="model",
                    signature=signature,
                    input_example=input_example,
                    serialization_format="pickle",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
            print(
                f"[{model_key}] val_f1={val_metrics['f1']:.4f}, "
                f"val_roc_auc={val_metrics['roc_auc']:.4f}, "
                f"test_prod_f1={test_metrics['f1']:.4f}, "
                f"test_prod_roc_auc={test_metrics['roc_auc']:.4f}"
            )

            is_better = (val_metrics["f1"] > best_val_f1) or (
                np.isclose(val_metrics["f1"], best_val_f1) and val_metrics["roc_auc"] > best_val_auc
            )
            if is_better:
                best_val_f1 = val_metrics["f1"]
                best_val_auc = val_metrics["roc_auc"]
                best_run_id = run.info.run_id
                best_model_key = model_key

    best_model_uri = f"runs:/{best_run_id}/model"
    registered_version = mlflow.register_model(
        model_uri=best_model_uri,
        name=registered_model_name,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_tag(registered_model_name, "best_algorithm", best_model_key)
    client.set_model_version_tag(
        name=registered_model_name,
        version=registered_version.version,
        key="selection_metric",
        value=f"val_f1={best_val_f1:.4f}, val_roc_auc={best_val_auc:.4f}",
    )

    print(
        f"\nRegistered '{registered_model_name}' version {registered_version.version} "
        f"from '{best_model_key}' (run_id={best_run_id}, val_f1={best_val_f1:.4f})"
    )
    return best_run_id, best_val_f1


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model training and MLflow registration."""
    project_root = Path(__file__).resolve().parents[2]
    db_path = (project_root / "mlflow.db").resolve().as_posix()
    default_tracking_uri = f"sqlite:///{db_path}"

    parser = argparse.ArgumentParser(description="Train models and register best in MLflow.")
    parser.add_argument(
        "--train-data",
        type=Path,
        default=project_root / "data" / "train.csv",
        help="Path to training CSV",
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        default=project_root / "data" / "test_production.csv",
        help="Path to production test CSV",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=default_tracking_uri,
        help="MLflow tracking URI (defaults to local SQLite database)",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="maint-ops-motor-failure",
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="MotorFailurePredictor",
        help="Registered model name in MLflow Model Registry",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training_pipeline(
        train_path=args.train_data,
        test_path=args.test_data,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        registered_model_name=args.model_name,
        seed=args.seed,
    )