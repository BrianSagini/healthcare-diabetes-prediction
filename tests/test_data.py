import pandas as pd
import pytest

from diabetes_risk.data import FEATURE_COLUMNS, load_dataset, prepare_features


def test_load_dataset_validates_schema_and_target(tmp_path):
    frame = pd.DataFrame(
        [[1, 100, 70, 20, 80, 25.0, 0.3, 30, 0],
         [2, 140, 80, 25, 100, 31.0, 0.5, 45, 1]],
        columns=[*FEATURE_COLUMNS, "Outcome"],
    )
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert loaded.shape == (2, 9)


def test_load_dataset_rejects_invalid_target(tmp_path):
    frame = pd.DataFrame(
        [[1, 100, 70, 20, 80, 25.0, 0.3, 30, 2],
         [2, 140, 80, 25, 100, 31.0, 0.5, 45, 1]],
        columns=[*FEATURE_COLUMNS, "Outcome"],
    )
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="only 0 and 1"):
        load_dataset(path)


def test_prepare_features_only_masks_documented_zero_measurements():
    frame = pd.DataFrame(
        {"Glucose": [0, 100], "Insulin": [0, 80], "Pregnancies": [0, 2]}
    )
    prepared = prepare_features(frame)
    assert pd.isna(prepared.loc[0, "Glucose"])
    assert pd.isna(prepared.loc[0, "Insulin"])
    assert prepared.loc[0, "Pregnancies"] == 0
