import numpy as np
import pandas as pd

from diabetes_risk.data import FEATURE_COLUMNS, prepare_features
from diabetes_risk.train import build_pipeline


def test_logistic_pipeline_fits_with_missing_measurements():
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(80, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    frame["Glucose"] = frame["Glucose"].abs() + 80
    frame["Pregnancies"] = frame["Pregnancies"].abs().round().astype(int)
    frame.loc[0, "Insulin"] = 0
    features = prepare_features(frame)
    target = pd.Series([0, 1] * 40)

    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(features, target)

    probabilities = pipeline.predict_proba(features)
    assert probabilities.shape == (80, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_random_forest_pipeline_fits():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(80, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    frame["Glucose"] = frame["Glucose"].abs() + 90
    target = pd.Series([0, 1] * 40)

    pipeline = build_pipeline("random_forest")
    pipeline.fit(frame, target)
    assert pipeline.predict(frame).shape == (80,)
