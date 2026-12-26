import pandas as pd
import pytest
from src.data import FEATURE_COLUMNS,TARGET_COLUMN,validate_housing_frame
def sample_frame(): return pd.DataFrame([{**{f:float(i+1) for f in FEATURE_COLUMNS},TARGET_COLUMN:float(i+1)/10} for i in range(10)])
def test_validate_returns_required_columns():
    clean=validate_housing_frame(sample_frame()); assert list(clean.columns)==FEATURE_COLUMNS+[TARGET_COLUMN]; assert len(clean)==10
def test_drops_missing_target_rows():
    frame=sample_frame(); frame.loc[0,TARGET_COLUMN]=None; assert len(validate_housing_frame(frame))==9
def test_rejects_missing_columns():
    with pytest.raises(ValueError,match="Missing required columns"): validate_housing_frame(pd.DataFrame({"MedInc":[1.0]}))
def test_rejects_empty_target_data():
    frame=sample_frame(); frame[TARGET_COLUMN]=None
    with pytest.raises(ValueError,match="No rows"): validate_housing_frame(frame)
