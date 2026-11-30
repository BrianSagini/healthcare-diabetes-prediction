"""Generate README SVG figures from the latest model evaluation report.

This script uses only the Python standard library so CI does not need plotting
packages or network access to keep the repository's summary figures current.
"""

# ruff: noqa: I001

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any


INK = "#172033"
MUTED = "#64748b"
BLUE = "#2563eb"
TEAL = "#0f766e"
ORANGE = "#d97706"
RED = "#dc2626"
GREEN = "#15803d"


def svg_document(
    title: str,
    description: str,
    body: str,
    width: int = 900,
    height: int = 420,
) -> str:
    """Wrap SVG elements in an accessible, responsive document."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
        f'  <title id="title">{escape(title)}</title>\n'
        f'  <desc id="desc">{escape(description)}</desc>\n'
        f'  <rect width="{width}" height="{height}" rx="18" fill="#ffffff"/>\n'
        f'  {body}\n'
        f'</svg>\n'
    )


def text(
    x: float,
    y: float,
    value: str,
    size: int = 18,
    color: str = INK,
    weight: int = 400,
) -> str:
    """Return an escaped SVG text element."""
    return (
        f'<text x="{x}" y="{y}" font-family="Inter,Segoe UI,Arial,sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}">{escape(value)}</text>'
    )


def number(report: dict[str, Any], *path: str) -> float:
    """Read a nested numeric report value and fail clearly when it is missing."""
    value: Any = report
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Evaluation report is missing: {'.'.join(path)}")
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Evaluation value must be numeric: {'.'.join(path)}")
    return float(value)


def comparison_svg(report: dict[str, Any]) -> str:
    scores = report["methodology"]["cross_validation_roc_auc"]
    if not isinstance(scores, dict) or not scores:
        raise ValueError("No cross-validation ROC-AUC scores found")
    items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    width, height = 900, 330
    body = [
        text(44, 48, "Five-fold cross-validation ROC-AUC", 24, weight=700),
        text(44, 78, "Mean score on training folds only · higher is better", 15, MUTED),
    ]
    left, bar_width, top, row_gap = 270, 500, 130, 82
    for index, (name, score) in enumerate(items):
        if not 0 <= float(score) <= 1:
            raise ValueError(f"ROC-AUC outside [0, 1] for {name}")
        y = top + index * row_gap
        label = name.replace("_", " ").title()
        body.extend(
            [
                text(44, y + 28, label, 18, weight=600),
                f'<rect x="{left}" y="{y}" width="{bar_width}" height="30" rx="8" fill="#f1f5f9"/>',
                f'<rect x="{left}" y="{y}" width="{bar_width * float(score):.2f}" '
                f'height="30" rx="8" fill="{BLUE if index == 0 else TEAL}"/>',
                text(left + bar_width + 18, y + 23, f"{float(score):.4f}", 17, weight=700),
            ]
        )
    selected = str(report["methodology"].get("selected_model", ""))
    body.append(
        text(
            44,
            300,
            f"Selected model: {selected.replace('_', ' ').title()}",
            16,
            GREEN,
            600,
        )
    )
    return svg_document(
        "Cross-validation model comparison",
        (
            "Mean five-fold cross-validation ROC-AUC scores for candidate models. "
            "The selected model is chosen using training data only."
        ),
        "\n  ".join(body),
        width,
        height,
    )


def performance_svg(report: dict[str, Any]) -> str:
    metrics = report["holdout_metrics"]
    keys = [
        ("ROC-AUC", "roc_auc", BLUE),
        ("Accuracy", "accuracy", TEAL),
        ("Recall", "recall_sensitivity", ORANGE),
        ("Precision", "precision", RED),
        ("Specificity", "specificity", GREEN),
        ("F1 score", "f1", "#7c3aed"),
    ]
    width, height = 900, 470
    body = [
        text(44, 48, "Held-out model performance", 24, weight=700),
        text(44, 78, "Metrics at the configured decision threshold", 15, MUTED),
    ]
    left, bar_width, top, row_gap = 190, 540, 120, 52
    for label, key, color in keys:
        score = number({"metrics": metrics}, "metrics", key)
        if not 0 <= score <= 1:
            raise ValueError(f"Metric outside [0, 1]: {key}")
        y = top + keys.index((label, key, color)) * row_gap
        body.extend(
            [
                text(44, y + 23, label, 17, weight=600),
                f'<rect x="{left}" y="{y}" width="{bar_width}" height="24" rx="7" fill="#f1f5f9"/>',
                f'<rect x="{left}" y="{y}" width="{bar_width * score:.2f}" '
                f'height="24" rx="7" fill="{color}"/>',
                text(left + bar_width + 18, y + 20, f"{score:.1%}", 16, weight=700),
            ]
        )
    threshold = number({"metrics": metrics}, "metrics", "threshold")
    holdout_count = sum(
        number({"metrics": metrics}, "metrics", "confusion_matrix", key)
        for key in ("tn", "fp", "fn", "tp")
    )
    body.append(
        text(
            44,
            445,
            f"Decision threshold: {threshold:.2f} · "
            f"Holdout observations: {holdout_count:.0f}",
            14,
            MUTED,
        )
    )
    return svg_document(
        "Held-out model performance metrics",
        "ROC-AUC, accuracy, recall, precision, specificity and F1 score on the held-out test set.",
        "\n  ".join(body),
        width,
        height,
    )


def confusion_matrix_svg(report: dict[str, Any]) -> str:
    matrix = report["holdout_metrics"]["confusion_matrix"]
    values = {
        key: int(number({"matrix": matrix}, "matrix", key))
        for key in ("tn", "fp", "fn", "tp")
    }
    width, height = 900, 390
    cell_w, cell_h, x0, y0 = 210, 105, 330, 145
    cells = [
        ("tn", "True negative", x0, y0, "#dcfce7", GREEN),
        ("fp", "False positive", x0 + cell_w + 14, y0, "#ffedd5", ORANGE),
        ("fn", "False negative", x0, y0 + cell_h + 14, "#fee2e2", RED),
        ("tp", "True positive", x0 + cell_w + 14, y0 + cell_h + 14, "#dbeafe", BLUE),
    ]
    body = [
        text(44, 48, "Holdout confusion matrix", 24, weight=700),
        text(44, 78, "Actual class by predicted class", 15, MUTED),
        text(x0 + 95, 125, "Predicted 0", 15, MUTED, 600),
        text(x0 + cell_w + 95, 125, "Predicted 1", 15, MUTED, 600),
        text(205, y0 + 60, "Actual 0", 16, MUTED, 600),
        text(205, y0 + cell_h + 74, "Actual 1", 16, MUTED, 600),
    ]
    for key, label, x, y, fill, accent in cells:
        body.extend(
            [
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" rx="12" fill="{fill}"/>',
                text(x + 18, y + 34, label, 15, accent, 600),
                text(x + 18, y + 78, str(values[key]), 30, INK, 700),
            ]
        )
    body.append(text(44, 378, f"Total holdout observations: {sum(values.values())}", 14, MUTED))
    return svg_document(
        "Holdout confusion matrix",
        (
            f"True negatives {values['tn']}, false positives {values['fp']}, "
            f"false negatives {values['fn']}, true positives {values['tp']}."
        ),
        "\n  ".join(body),
        width,
        height,
    )


def generate(report_path: Path, output_dir: Path) -> list[Path]:
    """Generate all README figures from one evaluation report."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if "methodology" not in report or "holdout_metrics" not in report:
        raise ValueError("Evaluation report does not contain methodology and holdout_metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "model-comparison.svg": comparison_svg(report),
        "holdout-performance.svg": performance_svg(report),
        "holdout-confusion-matrix.svg": confusion_matrix_svg(report),
    }
    paths = []
    for filename, content in figures.items():
        path = output_dir / filename
        path.write_text(content + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/evaluation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    for path in generate(args.report, args.output_dir):
        print(f"Generated {path}")


if __name__ == "__main__":
    main()
