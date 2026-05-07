from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_pad_metrics(y_true, y_score, threshold: float = 0.5) -> Dict[str, object]:
    """
    label convention:
        1 = real/live/bona fide
        0 = fake/attack/spoof

    y_score:
        xác suất/score model dự đoán ảnh là real/live.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    fake_mask = y_true == 0
    real_mask = y_true == 1

    apcer = float(np.sum(y_pred[fake_mask] == 1) / max(np.sum(fake_mask), 1))
    bpcer = float(np.sum(y_pred[real_mask] == 0) / max(np.sum(real_mask), 1))
    acer = float((apcer + bpcer) / 2.0)

    out = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_live": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_live": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_live": float(f1_score(y_true, y_pred, zero_division=0)),
        "apcer": apcer,
        "bpcer": bpcer,
        "acer": acer,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }

    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        out["roc_auc"] = None

    return out


def find_best_threshold(y_true, y_score, metric: str = "acer", thresholds: Optional[Iterable[float]] = None) -> Dict[str, object]:
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    best_t = 0.5
    best_m = None
    best_value = None

    for t in thresholds:
        m = compute_pad_metrics(y_true, y_score, threshold=float(t))
        if metric == "acer":
            value = m["acer"]
            is_better = best_value is None or value < best_value
        elif metric == "f1":
            value = m["f1_live"]
            is_better = best_value is None or value > best_value
        elif metric == "apcer":
            value = m["apcer"]
            is_better = best_value is None or value < best_value
        else:
            raise ValueError("metric must be one of: acer, f1, apcer")

        if is_better:
            best_t = float(t)
            best_m = m
            best_value = value

    best_m = dict(best_m)
    best_m["selected_metric"] = metric
    best_m["selected_metric_value"] = float(best_value)
    return best_m


def metrics_by_attack_type(pred_df: pd.DataFrame, threshold: float = 0.5) -> Dict[str, Dict[str, object]]:
    result = {}
    for attack_type, part in pred_df.groupby("attack_type"):
        if len(part) == 0:
            continue
        result[str(attack_type)] = compute_pad_metrics(
            part["true_label"].values,
            part["live_score"].values,
            threshold=threshold,
        )
    return result
