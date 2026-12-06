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


@pytest.mark.parametrize('table_index', [0, 1, 2])
def test_duplicate_columns_rejected_before_join(table_index):
    frames = list(tables())
    frames[table_index] = pd.concat([frames[table_index], frames[table_index][['TransactionID']]], axis=1)
    with pytest.raises(ValueError, match='unique column'):
        temporal_diagnostics(*frames)


@pytest.mark.parametrize('kind', ['boolean_id', 'boolean_time', 'mixed_domain', 'naive_aware', 'prediction_nan'])
def test_ambiguous_alignment_domains_rejected(kind):
    ref, current, pred = tables()
    if kind == 'boolean_id': ref['TransactionID'] = [False, True]
    if kind == 'boolean_time': ref['TransactionDT'] = [False, True]
    if kind == 'mixed_domain': pred['TransactionDT'] = pd.to_datetime(pred.TransactionDT, unit='s', utc=True)
    if kind == 'naive_aware':
        ref['TransactionDT'] = pd.to_datetime(ref.TransactionDT, unit='s')
        for frame in (current, pred):
            frame['TransactionDT'] = pd.to_datetime(frame.TransactionDT, unit='s', utc=True)
    if kind == 'prediction_nan': pred.loc[0, 'TransactionDT'] = np.nan
    with pytest.raises(ValueError): temporal_diagnostics(ref, current, pred)


def test_equivalent_timezone_instants_align_without_mutation():
    ref, current, pred = tables()
    for frame in (ref, current, pred):
        frame['TransactionDT'] = pd.to_datetime(frame.TransactionDT, unit='s', utc=True)
    pred['TransactionDT'] = pred.TransactionDT.dt.tz_convert('Asia/Calcutta')
    assert temporal_diagnostics(ref, current, pred)['overall']['rows'] == 4


def test_column_role_collision_rejected():
    with pytest.raises(ValueError, match='distinct names'):
        temporal_diagnostics(*tables(), entity_column='TransactionID')
