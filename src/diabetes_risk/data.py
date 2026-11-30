"""Dataset loading, schema validation and feature preparation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
INVALID_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
REQUIRED_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and validate its schema and target."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    frame = pd.read_csv(file_path)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError("Dataset is empty")

    frame = frame[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("Outcome contains missing or non-numeric values")
    target_values = set(frame[TARGET_COLUMN].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Outcome must contain only 0 and 1; found {target_values}")
    if frame[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Both target classes must be present")

    return frame


def prepare_features(features: pd.DataFrame) -> pd.DataFrame:
    """Convert documented invalid zero measurements to missing values.

    This function intentionally does not impute. Imputation is fitted inside
    the model pipeline so that validation and test data cannot influence it.
    """
    prepared = features.copy()
    for column in INVALID_ZERO_COLUMNS:
        if column in prepared.columns:
            prepared[column] = prepared[column].mask(prepared[column] == 0)
    return prepared
