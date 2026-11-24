import numpy as np
import pandas as pd
import pytest

from fraudshift.intelligence import distribution_shift, emerging_report, ReferenceAnomalyDetector


def windows():
    reference = pd.DataFrame({'transaction_id': [f'r{i}' for i in range(100)],
        'timestamp': pd.date_range('2020-01-01', periods=100, freq='h', tz='UTC'),
        'amount': np.linspace(1, 100, 100), 'sender_id': ['known'] * 100,
        'receiver_id': ['shop'] * 100, 'fraud_label': [0, 1] * 50})
    current = reference.copy()
    current['transaction_id'] = [f'c{i}' for i in range(100)]
    current['timestamp'] += pd.Timedelta(days=10)
    current['amount'] += 1000
    current.loc[:9, 'sender_id'] = 'new'
    return reference, current


def test_shift_and_missingness_use_reference_bins():
    x = pd.Series(np.linspace(0, 1, 100))
    assert distribution_shift(x, x)['psi'] == 0
    shifted = distribution_shift(x, x + 100)
    assert shifted['shift_flag'] and shifted['ks_statistic'] == 1
    missing = distribution_shift(x, pd.Series([np.nan] * 100))
    assert missing['current_missing_fraction'] == 1
    assert missing['ks_statistic'] is None
    assert distribution_shift(pd.Series([3.] * 100), pd.Series([99.] * 100))['psi'] > .2
    assert distribution_shift(pd.Series([None] * 30), x)['status'] == 'insufficient_reference'


def test_novelty_relationships_and_prevalence_are_separate():
    ref, cur = windows()
    a = emerging_report(ref, cur)
    assert a['novelty']['unseen_rows'] == a['relationships']['unseen_relationship_rows'] == 10
    assert a['novelty']['unseen_unique_values'] == 1
    changed = cur.copy(); changed['fraud_label'] = 1
    b = emerging_report(ref, changed)
    assert a['distribution'] == b['distribution'] and a['novelty'] == b['novelty']
    assert a['prevalence']['current']['observed_fraction'] == .5
    assert b['prevalence']['current']['observed_fraction'] == 1
    assert a['activity']['reference']['transactions_per_hour'] == 1


def test_future_windows_and_currency_pooling_rejected():
    ref, cur = windows()
    cur.loc[0, 'timestamp'] = ref.timestamp.max()
    with pytest.raises(ValueError): emerging_report(ref, cur)
    ref, cur = windows(); ref['currency'] = 'USD'; cur['currency'] = 'INR'
    with pytest.raises(ValueError, match='currency'): emerging_report(ref, cur)


def test_reference_only_anomaly_baseline_reproducible_and_label_blind():
    ref, cur = windows()
    a = ReferenceAnomalyDetector().fit(ref)
    normal = a.score(ref)
    unusual = a.score(cur)
    changed = ref.copy(); changed['fraud_label'] = 1
    b = ReferenceAnomalyDetector().fit(changed)
    np.testing.assert_array_equal(unusual, b.score(cur))
    assert unusual.mean() > normal.mean()
    # Scoring never refits or changes the reference forest.
    np.testing.assert_array_equal(normal, a.score(ref))
    with pytest.raises(ValueError): ReferenceAnomalyDetector(('fraud_label',))


def test_small_samples_and_invalid_values_are_explicit():
    assert not distribution_shift(pd.Series([1, 2]), pd.Series([10, 20]))['shift_flag']
    with pytest.raises(ValueError): distribution_shift(pd.Series([1]), pd.Series([np.inf]))
    with pytest.raises(ValueError): ReferenceAnomalyDetector().fit(pd.DataFrame({'amount': [1]}))
