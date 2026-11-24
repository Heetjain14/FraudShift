import numpy as np
import pandas as pd
import pytest

from fraudshift.baseline import _metrics
from fraudshift.evaluation import evaluation_metrics, temporal_diagnostics


def tables():
    ref = pd.DataFrame({'TransactionID': [1, 2], 'TransactionDT': [0, 1], 'card1': ['a', 'b']})
    current = pd.DataFrame({'TransactionID': [3, 4, 5, 6], 'TransactionDT': [2, 2, 3, 4],
                            'card1': ['a', 'new', None, 'new'], 'isFraud': [0, 1, 1, 0]})
    pred = pd.DataFrame({'TransactionID': [6, 5, 4, 3], 'TransactionDT': [4, 3, 2, 2],
                         'fraud_score': [.1, .8, .9, .2]})
    return ref, current, pred


def test_existing_metrics_preserved_and_id_order_independent():
    ref, current, pred = tables()
    report = temporal_diagnostics(ref, current, pred, periods=4)
    assert report['overall']['average_precision'] == 1
    assert report['overall']['confusion_matrix'] == {'tn': 2, 'fp': 0, 'fn': 0, 'tp': 2}
    assert report['novelty']['unseen']['rows'] == 2
    assert report['novelty']['missing']['rows'] == 1
    assert [p['metrics']['rows'] for p in report['periods']] == [2, 1, 1]
    assert temporal_diagnostics(ref, current, pred.sample(frac=1, random_state=2)) == temporal_diagnostics(ref, current, pred)
    old = _metrics(pd.Series([0, 1, 1, 0]), np.array([.2, .9, .8, .1]), .5)
    assert all(report['overall'][key] == value for key, value in old.items())


@pytest.mark.parametrize('change', ['duplicate', 'missing', 'extra', 'overlap', 'time', 'wrong_time', 'no_time'])
def test_reject_misalignment_or_future_reference(change):
    ref, current, pred = tables()
    if change == 'duplicate': pred.loc[0, 'TransactionID'] = 5
    if change == 'missing': pred = pred.iloc[:-1]
    if change == 'extra': pred.loc[0, 'TransactionID'] = 99
    if change == 'overlap': ref.loc[0, 'TransactionID'] = 3
    if change == 'time': ref.loc[0, 'TransactionDT'] = 2
    if change == 'wrong_time': pred.loc[0, 'TransactionDT'] = 3
    if change == 'no_time': pred = pred.drop(columns='TransactionDT')
    with pytest.raises(ValueError): temporal_diagnostics(ref, current, pred)


def test_single_class_empty_and_invalid_scores():
    assert evaluation_metrics([0, 0], [.1, .9], .5)['roc_auc'] is None
    assert evaluation_metrics([], [], .5)['rows'] == 0
    for scores in [[np.nan], [1.1], [-.1]]:
        with pytest.raises(ValueError): evaluation_metrics([0], scores, .5)


def test_reports_do_not_select_threshold_or_mutate_inputs():
    ref, current, pred = tables()
    original = [f.copy(deep=True) for f in (ref, current, pred)]
    a = temporal_diagnostics(ref, current, pred, threshold=.75)
    changed = current.copy(); changed['isFraud'] = 1 - changed.isFraud
    b = temporal_diagnostics(ref, changed, pred, threshold=.75)
    assert a['threshold'] == b['threshold'] == .75
    assert a['overall']['alert_count'] == b['overall']['alert_count'] == 2
    for actual, expected in zip((ref, current, pred), original): pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1, 2])
def test_invalid_threshold(bad):
    with pytest.raises(ValueError): evaluation_metrics([0, 1], [.1, .9], bad)
