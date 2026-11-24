from __future__ import annotations

import pandas as pd
import pytest
import importlib.abc
import sys


class _NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ImportError('PyTorch runtime deliberately disabled by --without-torch; no DLL import attempted.')


def pytest_configure(config):
    if config.getoption('--without-torch'):
        config._fraudshift_no_torch = _NoTorch()
        sys.meta_path.insert(0, config._fraudshift_no_torch)


def pytest_unconfigure(config):
    guard = getattr(config, '_fraudshift_no_torch', None)
    if guard in sys.meta_path:
        sys.meta_path.remove(guard)


def pytest_addoption(parser):
    parser.addoption('--without-torch', action='store_true',
                     help='Exclude neural runtime tests without probing the blocked DLL.')


def pytest_ignore_collect(collection_path, config):
    return config.getoption('--without-torch') and collection_path.name in {
        'test_gnn.py', 'test_fair_runner.py'}


def pytest_collection_modifyitems(config, items):
    if not config.getoption('--without-torch'):
        return
    requires_torch = {
        'test_mlp_synthetic_chronological_smoke',
        'test_assignment_matches_gnn_split_rule_when_torch_available',
        'test_isolated_workers_align_and_never_read_outer_labels',
        'test_worker_cancellation_preserves_incomplete_output_and_recovers',
        'test_worker_is_not_complete_until_post_write_validation_passes',
    }
    blocked = [item for item in items if item.originalname in requires_torch]
    items[:] = [item for item in items if item not in blocked]
    config.hook.pytest_deselected(items=blocked)


@pytest.fixture
def ieee_cis_smoke_dir(tmp_path):
    """Tiny synthetic schema fixture for software smoke tests; not model evidence."""
    transactions = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4],
        "isFraud": [0, 0, 1, 0],
        "TransactionDT": [100, 200, 300, 400],
        "card1": [10, 10, 20, 30],
        "amount": [5.0, None, 40.0, 6.0],
        "post_outcome": [0, 0, 1, 0],
    })
    identity = pd.DataFrame({"TransactionID": [1, 2], "DeviceInfo": ["a", None]})
    test_transactions = pd.DataFrame({"TransactionID": [5], "TransactionDT": [500], "card1": [40]})
    test_identity = pd.DataFrame({"TransactionID": [5], "DeviceInfo": ["b"]})
    submission = pd.DataFrame({"TransactionID": [5], "isFraud": [0.0]})
    for name, frame in {
        "train_transaction.csv": transactions,
        "train_identity.csv": identity,
        "test_transaction.csv": test_transactions,
        "test_identity.csv": test_identity,
        "sample_submission.csv": submission,
    }.items():
        frame.to_csv(tmp_path / name, index=False)
    return tmp_path
