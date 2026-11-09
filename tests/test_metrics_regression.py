"""Golden values for the v0.1 evaluation logic, frozen BEFORE any Phase 1 change.

If one of these fails, evaluation behaviour changed and every old number may be affected.
The precision/recall/F1 values were also checked by hand (8 alerts, 5 true positives, 6 frauds).
"""

import numpy as np
import pandas as pd
import pytest

from fraudshift.baseline import _metrics, _select_f1_threshold

LABELS = pd.Series([0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0])
SCORES = np.array([.1, .4, .35, .8, .65, .9, .2, .05, .5, .7, .15, .3, .6, .45, .25, .55, .1, .85, .4, .2])


def test_headline_metrics_are_frozen():
    metrics = _metrics(LABELS, SCORES, 0.5)
    assert metrics["average_precision"] == pytest.approx(0.8138888888888889, abs=1e-12)
    assert metrics["roc_auc"] == pytest.approx(0.8928571428571429, abs=1e-12)
    assert metrics["precision"] == pytest.approx(0.625, abs=1e-12)
    assert metrics["recall"] == pytest.approx(5 / 6, abs=1e-12)
    assert metrics["f1"] == pytest.approx(0.7142857142857143, abs=1e-12)
    assert metrics["brier_score"] == pytest.approx(0.141, abs=1e-12)


def test_alert_budgets_and_calibration_shape_are_frozen():
    metrics = _metrics(LABELS, SCORES, 0.5)
    for budget in ("top_0.1%", "top_1.0%", "top_5.0%"):
        assert metrics["alert_budgets"][budget]["alerts"] == 1
        assert metrics["alert_budgets"][budget]["precision"] == 1.0
        assert metrics["alert_budgets"][budget]["recall"] == pytest.approx(1 / 6)
    assert len(metrics["calibration_deciles"]) == 10


def test_validation_threshold_selection_is_frozen():
    assert _select_f1_threshold(LABELS, SCORES) == pytest.approx(0.6)
