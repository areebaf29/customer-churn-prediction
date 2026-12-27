import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics import scores

# Five customers, three of whom churn. Probabilities are deliberately well
# separated so every assertion below has one obvious right answer.
Y_TRUE = np.array([1, 1, 1, 0, 0])
PROBA = np.array([0.9, 0.7, 0.4, 0.3, 0.1])


def test_scores_at_the_default_threshold():
    r = scores(Y_TRUE, PROBA)
    # 0.9 and 0.7 clear 0.50, 0.4 and below do not.
    assert r["accuracy"] == pytest.approx(0.8)
    assert r["precision"] == pytest.approx(1.0)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(0.8)


def test_threshold_moves_precision_and_recall_but_not_roc_auc():
    # At 0.20 four customers are flagged: full recall, one false positive.
    # At 0.80 only the strongest churner is flagged: no false positives, weak recall.
    low = scores(Y_TRUE, PROBA, threshold=0.20)
    high = scores(Y_TRUE, PROBA, threshold=0.80)
    assert low["recall"] == pytest.approx(1.0)
    assert low["precision"] == pytest.approx(3 / 4)
    assert high["recall"] == pytest.approx(1 / 3)
    assert high["precision"] == pytest.approx(1.0)
    assert low["roc_auc"] == pytest.approx(high["roc_auc"])


def test_lowering_the_threshold_past_every_prediction_calls_everyone_a_churner():
    r = scores(Y_TRUE, PROBA, threshold=0.0)
    assert r["recall"] == pytest.approx(1.0)
    assert r["precision"] == pytest.approx(3 / 5)


def test_roc_auc_is_one_for_a_perfectly_ordered_score():
    assert scores(Y_TRUE, PROBA)["roc_auc"] == pytest.approx(1.0)


def test_roc_auc_drops_when_the_order_is_wrong():
    shuffled = scores(Y_TRUE, np.array([0.1, 0.2, 0.9, 0.4, 0.3]))
    assert shuffled["roc_auc"] < 1.0


def test_scores_returns_the_curve_it_computed_the_auc_from():
    r = scores(Y_TRUE, PROBA)
    fpr, tpr = r["roc"]
    assert len(fpr) == len(tpr) > 1
    assert fpr[0] == pytest.approx(0.0) and tpr[0] == pytest.approx(0.0)
    assert fpr[-1] == pytest.approx(1.0) and tpr[-1] == pytest.approx(1.0)


def test_scores_accepts_a_list_as_well_as_an_array():
    r = scores([1, 0, 1, 0], [0.8, 0.2, 0.6, 0.4])
    assert r["accuracy"] == pytest.approx(1.0)


def test_a_threshold_above_every_probability_predicts_nobody():
    # No positive predictions: recall is 0 and sklearn scores precision as 0.
    r = scores(Y_TRUE, PROBA, threshold=1.01)
    assert r["recall"] == pytest.approx(0.0)
    assert r["precision"] == pytest.approx(0.0)
    assert r["accuracy"] == pytest.approx(0.4)
    # roc_auc still describes the ranking, not the threshold.
    assert r["roc_auc"] == pytest.approx(1.0)


def test_a_threshold_of_one_keeps_a_perfectly_confident_prediction():
    r = scores(np.array([1, 0]), np.array([1.0, 0.9]), threshold=1.0)
    assert r["recall"] == pytest.approx(1.0)
    assert r["precision"] == pytest.approx(1.0)


def test_a_single_class_target_reports_no_roc_auc_instead_of_nan():
    # sklearn returns nan here, which used to flow straight into model selection.
    r = scores(np.array([1, 1, 1]), np.array([0.9, 0.5, 0.2]))
    assert r["roc_auc"] is None
    assert len(r["roc"][0]) == 0 and len(r["roc"][1]) == 0
    assert r["accuracy"] == pytest.approx(2 / 3)
    assert not np.isnan(r["accuracy"])


def test_a_single_class_target_of_zeros_is_also_handled():
    r = scores(np.array([0, 0]), np.array([0.4, 0.1]))
    assert r["roc_auc"] is None
    assert r["precision"] == pytest.approx(0.0)


def test_a_threshold_above_every_probability_does_not_warn():
    # precision is undefined when nothing is predicted; it used to warn on every
    # call and report 0.0 with a UserWarning printed into the training log.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = scores(Y_TRUE, PROBA, threshold=0.99)
    assert r["precision"] == 0.0
    assert r["recall"] == 0.0


def test_threshold_table_reports_each_threshold_once():
    from metrics import threshold_table

    table = threshold_table(Y_TRUE, PROBA, [0.20, 0.50, 0.80])
    assert [row["threshold"] for row in table] == [0.20, 0.50, 0.80]
    # At 0.20 every churner is caught and one stayer is flagged.
    assert table[0]["recall"] == pytest.approx(1.0)
    assert table[0]["precision"] == pytest.approx(3 / 4)
    assert table[1]["f1"] == pytest.approx(0.8)


def test_threshold_table_is_quiet_above_every_probability():
    import warnings

    from metrics import threshold_table

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = threshold_table(Y_TRUE, PROBA, [0.99])
    assert table[0]["precision"] == 0.0 and table[0]["f1"] == 0.0
