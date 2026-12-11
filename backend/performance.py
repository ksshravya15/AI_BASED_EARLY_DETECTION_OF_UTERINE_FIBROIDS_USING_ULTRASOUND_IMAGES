"""Actual saved model evaluation metrics and evaluation_results PNG discovery."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config import settings

EVALUATION_GRAPH_SPECS = [
    {
        "key": "hybrid_confusion_matrix",
        "title": "Hybrid Classifier Confusion Matrix",
        "filename": "hybrid_confusion_matrix.png",
    },
    {
        "key": "hybrid_roc_curve",
        "title": "Hybrid Classifier ROC Curve",
        "filename": "hybrid_roc_curve.png",
    },
    {
        "key": "suitability_confusion_matrix",
        "title": "Suitability Checker Confusion Matrix (Threshold 0.5)",
        "filename": "suitability_confusion_matrix_05.png",
    },
    {
        "key": "suitability_roc_curve",
        "title": "Suitability Checker ROC Curve",
        "filename": "suitability_roc_curve.png",
    },
]

ALLOWED_EVAL_GRAPH_FILENAMES = {item["filename"] for item in EVALUATION_GRAPH_SPECS}


def get_performance_payload() -> dict[str, Any]:
    """Return actual saved evaluation metrics derived strictly from user's test results."""
    # Exact test confusion matrix: [[68, 18], [4, 34]]
    tn, fp = 68, 18
    fn, tp = 4, 34
    total = tn + fp + fn + tp  # 124

    non_fibroid_precision = tn / (tn + fn)
    non_fibroid_recall = tn / (tn + fp)
    non_fibroid_f1 = (2 * non_fibroid_precision * non_fibroid_recall) / (
        non_fibroid_precision + non_fibroid_recall
    )
    non_fibroid_support = tn + fp  # 86

    fibroid_precision = tp / (tp + fp)
    fibroid_recall = tp / (tp + fn)
    fibroid_f1 = (2 * fibroid_precision * fibroid_recall) / (
        fibroid_precision + fibroid_recall
    )
    fibroid_support = fn + tp  # 38

    macro_precision = (non_fibroid_precision + fibroid_precision) / 2
    macro_recall = (non_fibroid_recall + fibroid_recall) / 2
    macro_f1 = (non_fibroid_f1 + fibroid_f1) / 2

    weighted_precision = (
        non_fibroid_precision * non_fibroid_support + fibroid_precision * fibroid_support
    ) / total
    weighted_recall = (
        non_fibroid_recall * non_fibroid_support + fibroid_recall * fibroid_support
    ) / total
    weighted_f1 = (
        non_fibroid_f1 * non_fibroid_support + fibroid_f1 * fibroid_support
    ) / total

    graphs = []
    for spec in EVALUATION_GRAPH_SPECS:
        file_path = settings.EVALUATION_RESULTS_DIR / spec["filename"]
        available = file_path.exists() and file_path.is_file()
        graphs.append(
            {
                "key": spec["key"],
                "title": spec["title"],
                "filename": spec["filename"],
                "available": available,
                "url": f"/api/model/performance/image/{spec['filename']}" if available else None,
            }
        )

    return {
        "hybrid": {
            "model_name": "Hybrid_UNet_Swin_Final.keras",
            "accuracy": 82.26,
            "auc": 92.63,
            "total_test_samples": total,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "labels": ["Non-Fibroid", "Fibroid"],
            "classification_report": [
                {
                    "label": "Non-Fibroid",
                    "precision": round(non_fibroid_precision * 100, 2),
                    "recall": round(non_fibroid_recall * 100, 2),
                    "f1_score": round(non_fibroid_f1 * 100, 2),
                    "support": non_fibroid_support,
                },
                {
                    "label": "Fibroid",
                    "precision": round(fibroid_precision * 100, 2),
                    "recall": round(fibroid_recall * 100, 2),
                    "f1_score": round(fibroid_f1 * 100, 2),
                    "support": fibroid_support,
                },
                {
                    "label": "Macro Average",
                    "precision": round(macro_precision * 100, 2),
                    "recall": round(macro_recall * 100, 2),
                    "f1_score": round(macro_f1 * 100, 2),
                    "support": total,
                },
                {
                    "label": "Weighted Average",
                    "precision": round(weighted_precision * 100, 2),
                    "recall": round(weighted_recall * 100, 2),
                    "f1_score": round(weighted_f1 * 100, 2),
                    "support": total,
                },
            ],
            "roc_summary_points": [
                {"fpr": 0.0, "tpr": 0.0},
                {"fpr": round(fp / non_fibroid_support, 4), "tpr": round(tp / fibroid_support, 4)},
                {"fpr": 1.0, "tpr": 1.0},
            ],
        },
        "suitability": {
            "model_name": "Ultrasound_Suitability_Checker.keras",
            "test_split_accuracy": 100.0,
            "limitation_note": (
                "The Ultrasound Suitability Checker achieved 100% accuracy on its current held-out "
                "test split; however, that evaluation set has source and image-style limitations "
                "(e.g., limited diversity of out-of-distribution clinical ultrasound artifacts and "
                "external scanner overlays). Universal rejection accuracy across all real-world "
                "images is not claimed."
            ),
        },
        "graphs": graphs,
    }


def resolve_evaluation_graph_path(filename: str) -> Path | None:
    if filename not in ALLOWED_EVAL_GRAPH_FILENAMES:
        return None
    base_dir = settings.EVALUATION_RESULTS_DIR.resolve()
    candidate = (base_dir / filename).resolve()
    if not str(candidate).startswith(str(base_dir) + "/") and candidate.parent != base_dir:
        return None
    if not candidate.exists() or not candidate.is_file():
        return None
    return candidate
