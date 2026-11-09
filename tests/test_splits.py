import numpy as np
import pandas as pd
import pytest

from fraudshift.baseline import chronological_split
from fraudshift.experiments.splits import (
    build_split_manifest,
    chronological_assignment,
    common_training_mask,
)


def make_data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 120, size=n))  # many ties on purpose
    ids = rng.permutation(np.arange(1000, 1000 + n))
    labels = (rng.random(n) < 0.2).astype(int)
    labels[:3], labels[-3:] = 1, 1
    return ids, times, labels


def test_assignment_matches_existing_baseline_split_rule():
    ids, times, labels = make_data()
    frame = pd.DataFrame({"TransactionID": ids, "TransactionDT": times, "isFraud": labels})
    legacy = chronological_split(frame)
    assignment, train_cut, validation_cut = chronological_assignment(times)
    for code, name in enumerate(("train", "validation", "test")):
        assert set(frame.TransactionID[assignment == code]) == set(legacy[name].TransactionID)
    assert train_cut < validation_cut


def test_assignment_matches_gnn_split_rule_when_torch_available():
    pytest.importorskip("torch")
    from fraudshift.gnn import chronological_indices

    _, times, _ = make_data(seed=3)
    assignment, _, _ = chronological_assignment(times)
    legacy = chronological_indices(times)
    for code, name in enumerate(("train", "validation", "test")):
        assert set(np.flatnonzero(assignment == code)) == set(legacy[name])


def test_equal_timestamps_never_straddle_a_boundary_and_order_is_chronological():
    ids, times, _ = make_data()
    assignment, _, _ = chronological_assignment(times)
    for t in np.unique(times):
        assert np.unique(assignment[times == t]).size == 1
    assert times[assignment == 0].max() < times[assignment == 1].min()
    assert times[assignment == 1].max() < times[assignment == 2].min()


def test_manifest_is_deterministic_disjoint_and_order_independent():
    ids, times, labels = make_data()
    first, _ = build_split_manifest(ids, times, labels)
    shuffle = np.random.default_rng(9).permutation(len(ids))
    second, _ = build_split_manifest(ids[shuffle], times[shuffle], labels[shuffle])
    assert first.split_id == second.split_id
    assert sum(first.rows.values()) == len(ids)
    assert len(set(first.id_sha256.values())) == 3


def test_subset_only_thins_training_and_changes_split_id():
    ids, times, labels = make_data(n=2000)
    full, full_mask = build_split_manifest(ids, times, labels)
    thin, thin_mask = build_split_manifest(ids, times, labels, train_subset_modulus=3)
    assert thin.rows["validation"] == full.rows["validation"]
    assert thin.rows["holdout"] == full.rows["holdout"]
    assert thin.id_sha256["holdout"] == full.id_sha256["holdout"]
    assert 0 < thin.rows["train"] < full.rows["train"]
    assert thin.split_id != full.split_id
    assert not (thin_mask & ~full_mask).any()  # subset is contained in full training


def test_subset_uses_the_legacy_stable_hash():
    ids = np.arange(1, 501)
    assignment = np.zeros(500, dtype=np.int8)
    expected = (pd.util.hash_pandas_object(pd.Series(ids), index=False) % 5 == 0).to_numpy()
    assert (common_training_mask(ids, assignment, 5) == expected).all()


def test_invalid_inputs_are_rejected_clearly():
    ids, times, labels = make_data()
    with pytest.raises(ValueError, match="unique"):
        build_split_manifest(np.zeros(len(ids), dtype=int), times, labels)
    with pytest.raises(ValueError, match="three distinct"):
        chronological_assignment(np.array([1, 1, 2, 2]))
    with pytest.raises(ValueError, match="missing"):
        chronological_assignment(np.array([1.0, np.nan, 3.0, 4.0]))
    with pytest.raises(ValueError, match="sum to less than 1"):
        chronological_assignment(times, 0.9, 0.2)
    with pytest.raises(ValueError, match="both label classes"):
        build_split_manifest(ids, times, np.zeros(len(ids), dtype=int))
