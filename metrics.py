"""Threshold-independent helpers used by the training script.

Kept apart from train_model.py so the metric code can be imported and tested
without running the pipeline (train_model.py reads the dataset at import time).
"""

import numpy as np
from sklearn.metrics import (accuracy_score, auc, f1_score, precision_score,
                             recall_score, roc_curve)


def scores(y_true, proba, threshold=0.50):
    """Classification metrics for probabilities at a decision threshold.

    Returns a dict with accuracy, precision, recall, f1, roc_auc and the raw
    (fpr, tpr) curve. roc_auc is threshold-independent: it does not move when
    `threshold` does. Accepts lists as well as arrays. `roc_auc` is None when
    y_true holds a single class, because the metric is undefined there.
    """
    proba = np.asarray(proba)
    y_true = np.asarray(y_true)
    pred = (proba >= threshold).astype(int)
    # ROC-AUC needs both classes. With one class present sklearn returns nan, which
    # then silently propagates into model selection, so report "not computable".
    if len(np.unique(y_true)) < 2:
        return {"accuracy": accuracy_score(y_true, pred),
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
                "roc_auc": None,
                "roc": (np.array([]), np.array([]))}
    fpr, tpr, _ = roc_curve(y_true, proba)
    # zero_division=0 here too: a threshold above every probability predicts
    # nobody, and sklearn otherwise warns and returns 0.0 for precision.
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": auc(fpr, tpr),
            "roc": (fpr, tpr)}


def threshold_table(y_true, proba, thresholds):
    """Precision, recall and F1 at each threshold, as a list of dicts.

    The training script swept the thresholds inline with a bare recall_score,
    which warned whenever a threshold predicted nobody. One place, one rule.
    """
    proba = np.asarray(proba)
    y_true = np.asarray(y_true)
    table = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        table.append({
            "threshold": round(float(t), 2),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
        })
    return table
