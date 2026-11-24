"""Reference-fitted distribution and novelty diagnostics, separate from fraud models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def _numeric(series):
    values = pd.to_numeric(series, errors='raise').astype(float).to_numpy()
    if np.isinf(values).any(): raise ValueError('Infinite values are not supported.')
    return values


def distribution_shift(reference, current, *, bins=10):
    """Reference-quantile PSI (with missing bucket) and descriptive two-sample KS.

    PSI 0.2 is an exploratory display flag, not a calibrated alarm. KS p-values
    assume independent samples and are not used as multiple-feature decisions.
    """
    if not 2 <= bins <= 50: raise ValueError('bins must be 2..50.')
    old, new = _numeric(reference), _numeric(current)
    if not len(old) or not len(new): raise ValueError('Both windows must be nonempty.')
    a, b = old[np.isfinite(old)], new[np.isfinite(new)]
    if not len(a):
        return {'status': 'insufficient_reference', 'psi': None, 'ks_statistic': None,
                'ks_pvalue_descriptive': None, 'shift_flag': False}
    if np.ptp(a) == 0:
        edges = np.array([-np.inf, np.nextafter(a[0], -np.inf), np.nextafter(a[0], np.inf), np.inf])
    else:
        edges = np.r_[-np.inf, np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))[1:-1], np.inf]
    old_counts = np.r_[np.histogram(a, edges)[0], len(old) - len(a)]
    new_counts = np.r_[np.histogram(b, edges)[0], len(new) - len(b)]
    p = (old_counts + .5) / (len(old) + .5 * len(old_counts))
    q = (new_counts + .5) / (len(new) + .5 * len(new_counts))
    psi = float(np.sum((q - p) * np.log(q / p)))
    ks = ks_2samp(a, b, method='asymp') if len(b) else None
    enough = min(len(a), len(b)) >= 30
    return {'status': 'ok' if enough else 'small_sample', 'psi': psi,
            'ks_statistic': float(ks.statistic) if ks else None,
            'ks_pvalue_descriptive': float(ks.pvalue) if ks and enough else None,
            'reference_missing_fraction': float(np.isnan(old).mean()),
            'current_missing_fraction': float(np.isnan(new).mean()),
            'shift_flag': bool(enough and psi >= .2), 'reference_rows': len(old), 'current_rows': len(new)}


def _chronology(reference, current):
    if reference.empty or current.empty or 'timestamp' not in reference or 'timestamp' not in current:
        raise ValueError('Nonempty reference/current windows require timestamp.')
    if reference.timestamp.isna().any() or current.timestamp.isna().any():
        raise ValueError('Window timestamps cannot be missing.')
    if reference.timestamp.max() >= current.timestamp.min():
        raise ValueError('Reference must end strictly before the current window; tied times cannot cross.')
    if 'transaction_id' in reference and 'transaction_id' in current:
        if reference.transaction_id.isin(current.transaction_id).any():
            raise ValueError('Reference/current transaction IDs overlap.')


def emerging_report(reference, current, *, numeric_fields=('amount',), entity_field='sender_id'):
    """Label-free feature/score drift and fixed-duration activity summaries.

    Optional labels contribute only an explicitly labelled prevalence summary.
    No detector is fitted on evaluation labels and no claim of concept drift is made.
    """
    _chronology(reference, current)
    result = {'distribution': {}, 'novelty': None, 'relationships': None,
              'prevalence': None, 'activity': {},
              'limitations': ['Distribution shift and novelty are not verified fraud or concept drift.',
                  'PSI flags use an exploratory fixed 0.2 threshold and minimum 30 finite samples per window.',
                  'KS p-values are descriptive, assume independence, and have no multiple-testing correction.',
                  'Entity values are uploader-defined proxies; currency amounts are never pooled across currencies.']}
    if 'currency' in reference or 'currency' in current:
        for frame in (reference, current):
            if 'currency' not in frame or frame.currency.isna().any():
                raise ValueError('Currency must be present in both windows or neither.')
        currencies = set(reference.currency) | set(current.currency)
        if len(currencies) != 1:
            raise ValueError('Analyze one currency at a time; no FX conversion or amount pooling is performed.')
    for field in numeric_fields:
        if field not in reference or field not in current:
            raise ValueError('Requested numeric field is missing: ' + field)
        result['distribution'][field] = distribution_shift(reference[field], current[field])
    for name, frame in [('reference', reference), ('current', current)]:
        # Include inactive interior hours; exposed duration makes comparisons interpretable.
        if frame.timestamp.max() - frame.timestamp.min() > pd.Timedelta(hours=10000):
            raise ValueError('Activity windows must span at most 10,000 hours; select a shorter window.')
        hourly = frame.set_index('timestamp').resample('h').size()
        result['activity'][name] = {'rows': len(frame), 'hours_observed': len(hourly),
            'transactions_per_hour': float(hourly.mean()),
            'hourly_volume': [{'timestamp': t.isoformat(), 'rows': int(n)} for t, n in hourly.items()]}
    if entity_field in reference and entity_field in current:
        old, new = reference[entity_field], current[entity_field]
        missing = new.isna()
        unseen = ~missing & ~new.isin(old.dropna())
        counts = new.dropna().value_counts()
        result['novelty'] = {'field': entity_field, 'unseen_rows': int(unseen.sum()),
            'unseen_unique_values': int(new[unseen].nunique()), 'missing_rows': int(missing.sum()),
            'seen_rows': int((~missing & ~unseen).sum()),
            'max_current_transactions_per_value': int(counts.max()) if len(counts) else 0}
    pair = ['sender_id', 'receiver_id']
    if set(pair).issubset(reference) and set(pair).issubset(current):
        old = set(map(tuple, reference[pair].dropna().to_numpy()))
        new = list(map(tuple, current[pair].dropna().to_numpy()))
        result['relationships'] = {'complete_relationship_rows': len(new),
            'unseen_relationship_rows': sum(p not in old for p in new),
            'new_unique_relationships': len(set(new) - old),
            'interpretation': 'Observed directed pairs only; no verified common ownership.'}
    if 'fraud_label' in reference and 'fraud_label' in current:
        result['prevalence'] = {}
        for name, frame in [('reference', reference), ('current', current)]:
            labels = pd.to_numeric(frame.fraud_label, errors='raise').dropna()
            if not labels.isin([0, 1]).all(): raise ValueError('Observed labels must be binary.')
            result['prevalence'][name] = {'labelled_rows': len(labels), 'unlabelled_rows': len(frame) - len(labels),
                'observed_fraction': float(labels.mean()) if len(labels) else None,
                'interpretation': 'Uploaded labels are unverified; availability/selection bias may change prevalence.'}
    return result


class ReferenceAnomalyDetector:
    """Median/MAD reference baseline; raw deviation scores are not fraud probabilities.

    Isolation Forest was investigated but its sklearn tree extension is also blocked
    by local Application Control. Robust deviation needs no additional native module.
    """
    def __init__(self, columns=('amount',), seed=13):
        self.columns, self.seed = tuple(columns), seed
        if not self.columns or set(self.columns) & {'fraud_label', 'fraud_score', 'transaction_id'}:
            raise ValueError('Use explicit numeric predictors, excluding labels, model scores and IDs.')

    def fit(self, reference):
        if len(reference) < 30: raise ValueError('At least 30 reference rows required.')
        values = np.column_stack([_numeric(reference[c]) for c in self.columns])
        if np.isnan(values).all(axis=0).any(): raise ValueError('All-missing reference feature.')
        self.medians = np.nanmedian(values, axis=0)
        self.scales = np.nanmedian(np.abs(values - self.medians), axis=0) * 1.4826
        # IQR fallback for zero MAD; fully constant features use a documented unit scale.
        iqr = (np.nanquantile(values, .75, axis=0) - np.nanquantile(values, .25, axis=0)) / 1.349
        self.scales = np.where(self.scales > 0, self.scales, np.where(iqr > 0, iqr, 1.))
        return self

    def score(self, current):
        if not hasattr(self, 'scales'): raise ValueError('Fit a declared reference first.')
        values = np.column_stack([_numeric(current[c]) for c in self.columns])
        return np.max(np.abs(np.where(np.isfinite(values), values, self.medians) - self.medians) / self.scales, axis=1)
