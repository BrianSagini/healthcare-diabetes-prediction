"""Train, compare and evaluate reproducible diabetes classification models."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from diabetes_risk.data import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset, prepare_features


def build_pipeline(model_name: str, random_state: int = 42) -> Pipeline:
    """Create a leakage-resistant preprocessing and estimator pipeline."""
    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=2_000,
            class_weight="balanced",
            random_state=random_state,
        )
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline(steps)


def calculate_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    """Calculate threshold-dependent and threshold-independent metrics."""
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(
            y_true, predictions, output_dict=True, zero_division=0
        ),
    }


def sha256_file(path: Path) -> str:
    """Return a SHA-256 digest for data provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(data_path: Path, output_dir: Path, report_dir: Path, threshold: float) -> dict:
    """Run stratified CV on training data and evaluate the selected model once."""
    frame = load_dataset(data_path)
    X = prepare_features(frame[FEATURE_COLUMNS])
    y = frame[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = ["logistic_regression", "random_forest"]
    cv_scores: dict[str, float] = {}
    for name in candidates:
        candidate = build_pipeline(name)
        scores = cross_val_score(candidate, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        cv_scores[name] = float(np.mean(scores))

    selected_name = max(cv_scores, key=cv_scores.get)
    selected_model = build_pipeline(selected_name)
    selected_model.fit(X_train, y_train)

    probabilities = selected_model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test.to_numpy(), probabilities, threshold)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "diabetes_risk_pipeline.joblib"
    joblib.dump(selected_model, model_path)

    run = {
        "project": "diabetes-risk-analytics",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(data_path),
            "sha256": sha256_file(data_path),
            "rows": int(frame.shape[0]),
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
            "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        },
        "methodology": {
            "test_size": 0.20,
            "random_state": 42,
            "cross_validation": "5-fold stratified CV on training partition only",
            "selection_metric": "mean cross-validated ROC-AUC",
            "selected_model": selected_name,
            "cross_validation_roc_auc": cv_scores,
            "decision_threshold": threshold,
        },
        "holdout_metrics": metrics,
        "model_artifact": str(model_path),
        "disclaimer": "Research output only; not clinically validated or intended for diagnosis.",
    }

    report_path = report_dir / "evaluation.json"
    report_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    summary = {
        "selected_model": selected_name,
        "cross_validation_roc_auc": cv_scores,
        "holdout_metrics": {k: v for k, v in metrics.items() if k != "classification_report"},
        "model_path": str(model_path),
        "report_path": str(report_path),
    }
    print(json.dumps(summary, indent=2))
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/diabetes.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    train(args.data, args.models_dir, args.reports_dir, args.threshold)


if __name__ == "__main__":
    main()
