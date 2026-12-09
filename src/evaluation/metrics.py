"""Evaluation metrics matching Section 3.6 and Phase 5 requirements."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither / Neutral",
}


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    labels: tuple[int, ...] = (0, 1, 2),
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute overall, macro, weighted, and per-class evaluation metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot evaluate metrics on empty arrays.")

    names = class_names or DEFAULT_CLASS_NAMES
    accuracy = float(accuracy_score(yt, yp))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        yt, yp, labels=list(labels), average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        yt, yp, labels=list(labels), average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        yt, yp, labels=list(labels), average=None, zero_division=0
    )

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls_id in enumerate(labels):
        per_class[str(cls_id)] = {
            "name": names.get(cls_id, str(cls_id)),
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1": float(per_f1[idx]),
            "support": int(per_sup[idx]),
        }

    hate_stats = per_class.get("0", {"precision": 0.0, "recall": 0.0, "f1": 0.0})
    cm = confusion_matrix(yt, yp, labels=list(labels)).tolist()
    target_names = [names.get(c, str(c)) for c in labels]
    report_dict = classification_report(
        yt,
        yp,
        labels=list(labels),
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        yt,
        yp,
        labels=list(labels),
        target_names=target_names,
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "hate_precision": float(hate_stats["precision"]),
        "hate_recall": float(hate_stats["recall"]),
        "hate_f1": float(hate_stats["f1"]),
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


SCALAR_METRIC_KEYS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "hate_precision",
    "hate_recall",
    "hate_f1",
)


def aggregate_seed_metrics(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scalar metrics (mean & std) across multiple random seeds."""
    if not seed_results:
        raise ValueError("seed_results cannot be empty.")

    aggregated: dict[str, Any] = {"num_seeds": len(seed_results)}
    for key in SCALAR_METRIC_KEYS:
        vals = [float(res[key]) for res in seed_results]
        aggregated[key] = float(np.mean(vals))
        aggregated[f"{key}_std"] = float(np.std(vals, ddof=0))
    return aggregated
