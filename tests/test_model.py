import numpy as np
import pandas as pd
import pytest

from src.data import FEATURE_COLUMNS, TARGET_COLUMN
from src.model import load_model, save_model, train_and_evaluate


def sample_frame(n=100):
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        rng.uniform(1, 10, size=(n, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    frame[TARGET_COLUMN] = (
        0.4 * frame["MedInc"] + 0.03 * frame["HouseAge"] + 0.1
    )
    return frame


def test_training_returns_model_and_metrics():
    model, metrics = train_and_evaluate(sample_frame())
    assert hasattr(model, "predict")
    assert metrics["model"] == "Linear Regression"
    assert metrics["testing_rows"] == 20
    assert {"mae", "mse", "rmse", "r2"}.issubset(metrics)
    assert metrics["rmse"] >= 0


def test_invalid_test_size_is_rejected():
    with pytest.raises(ValueError, match="test_size"):
        train_and_evaluate(sample_frame(), test_size=0.05)


def test_training_rejects_too_few_rows():
    with pytest.raises(ValueError, match="At least 5"):
        train_and_evaluate(sample_frame(n=4))


def test_model_save_and_load(tmp_path):
    frame = sample_frame()
    model, _ = train_and_evaluate(frame)
    path = tmp_path / "nested" / "model.joblib"
    save_model(model, path)
    loaded = load_model(path)
    assert np.allclose(
        model.predict(frame[FEATURE_COLUMNS]),
        loaded.predict(frame[FEATURE_COLUMNS]),
    )


def test_missing_model_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run"):
        load_model(tmp_path / "missing.joblib")
