from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def classification_metrics(labels: list[float], logits: list[float]) -> dict[str, float]:
    y_true = np.asarray(labels).astype(int)
    y_score = 1.0 / (1.0 + np.exp(-np.asarray(logits)))
    y_pred = (y_score >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(set(y_true.tolist())) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    metrics["sensitivity_ad"] = tp / max(tp + fn, 1)
    metrics["specificity_control"] = tn / max(tn + fp, 1)
    return metrics
