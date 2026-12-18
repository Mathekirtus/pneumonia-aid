"""Binary classification evaluation metrics including Sensitivity & Specificity (plan v1.1 §4.4.1)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full medical screening metrics for positive class = 1 (PNEUMONIA)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    pred = (yp >= float(threshold)).astype(np.int64)

    cm = confusion_matrix(yt, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    recall = float(recall_score(yt, pred, zero_division=0))
    precision = float(precision_score(yt, pred, zero_division=0))
    f1 = float(f1_score(yt, pred, zero_division=0))
    acc = float(accuracy_score(yt, pred))

    if len(np.unique(yt)) == 2:
        roc_auc = float(roc_auc_score(yt, yp))
        pr_auc = float(average_precision_score(yt, yp))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "threshold": float(threshold),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
