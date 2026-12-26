"""Dataset loading and validation utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

TARGET_COLUMN = "MedHouseVal"
FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
FEATURE_LABELS = {
    "MedInc": "Median income (tens of thousands of USD)",
    "HouseAge": "Median house age (years)",
    "AveRooms": "Average rooms per household",
    "AveBedrms": "Average bedrooms per household",
    "Population": "Neighbourhood population",
    "AveOccup": "Average household occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}


def load_housing_data(as_frame: bool = True) -> pd.DataFrame:
    """Load California Housing from scikit-learn (downloads on first use)."""
    dataset = fetch_california_housing(as_frame=as_frame)
    frame = dataset.frame.copy()
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )
    return frame[required].copy()


def validate_housing_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a housing DataFrame without mutating the input.

    Missing feature values are retained for pipeline imputation. Rows with
    missing or non-finite target values are removed.
    """
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean = frame[required].copy()
    for column in required:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")

    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(subset=[TARGET_COLUMN])
    if clean.empty:
        raise ValueError("No rows with a valid target value were found.")

    return clean
