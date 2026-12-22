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
    `threshold` does. Accepts lists as well as arrays.
    """
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, proba)
    return {"accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred),
            "roc_auc": auc(fpr, tpr),
            "roc": (fpr, tpr)}
