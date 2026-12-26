"""Model training, evaluation and persistence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import FEATURE_COLUMNS, TARGET_COLUMN, validate_housing_frame

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Create preprocessing and Linear Regression pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", LinearRegression()),
        ]
    )


def train_and_evaluate(
    frame: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train on a reproducible holdout split and return model and metrics."""
    clean = validate_housing_frame(frame)
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4.")
    if len(clean) < 5:
        raise ValueError("At least 5 valid rows are required for training.")

    features = clean[FEATURE_COLUMNS]
    target = clean[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=RANDOM_STATE,
    )

    model = build_pipeline()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    mse = float(mean_squared_error(y_test, predictions))
    metrics: dict[str, Any] = {
        "model": "Linear Regression",
        "random_state": RANDOM_STATE,
        "test_size": test_size,
        "dataset_rows": int(len(clean)),
        "training_rows": int(len(x_train)),
        "testing_rows": int(len(x_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_test, predictions)),
        "target_unit": "hundreds of thousands of USD",
        "features": FEATURE_COLUMNS,
    }
    return model, metrics


def save_model(model: Pipeline, path: str | Path) -> None:
    """Persist a fitted model, creating parent directories when required."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)


def load_model(path: str | Path) -> Pipeline:
    """Load a persisted model and check that it supports prediction."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Model file not found: {source}. Run `python train.py` first."
        )

    model = joblib.load(source)
    if not hasattr(model, "predict"):
        raise TypeError("Saved artifact is not a compatible prediction model.")
    return model


def save_metrics(metrics: dict[str, Any], path: str | Path) -> None:
    """Write evaluation metrics as readable JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )
