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
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.data import FEATURE_COLUMNS,TARGET_COLUMN,validate_housing_frame
RANDOM_STATE=42
def build_pipeline() -> Pipeline:
    """Create preprocessing and Linear Regression pipeline."""
    return Pipeline([("imputer",SimpleImputer(strategy="median")),("regressor",LinearRegression())])
def train_and_evaluate(frame: pd.DataFrame,test_size: float=0.2) -> tuple[Pipeline,dict[str,Any]]:
    """Train on reproducible holdout split and return fitted model and metrics."""
    clean=validate_housing_frame(frame)
    if not 0.1<=test_size<=0.4: raise ValueError("test_size must be between 0.1 and 0.4.")
    X,y=clean[FEATURE_COLUMNS],clean[TARGET_COLUMN]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=RANDOM_STATE)
    model=build_pipeline(); model.fit(X_train,y_train); pred=model.predict(X_test); mse=float(mean_squared_error(y_test,pred))
    metrics={"model":"Linear Regression","random_state":RANDOM_STATE,"test_size":test_size,"dataset_rows":int(len(clean)),"training_rows":int(len(X_train)),"testing_rows":int(len(X_test)),"mae":float(mean_absolute_error(y_test,pred)),"mse":mse,"rmse":float(np.sqrt(mse)),"r2":float(r2_score(y_test,pred)),"target_unit":"hundreds of thousands of USD","features":FEATURE_COLUMNS}
    return model,metrics
def save_model(model: Pipeline,path: str|Path) -> None:
    destination=Path(path); destination.parent.mkdir(parents=True,exist_ok=True); joblib.dump(model,destination)
def load_model(path: str|Path) -> Pipeline:
    source=Path(path)
    if not source.exists(): raise FileNotFoundError(f"Model file not found: {source}. Run `python train.py` first.")
    model=joblib.load(source)
    if not hasattr(model,"predict"): raise TypeError("Saved artifact is not a compatible prediction model.")
    return model
def save_metrics(metrics: dict[str,Any],path: str|Path) -> None:
    destination=Path(path); destination.parent.mkdir(parents=True,exist_ok=True); destination.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
