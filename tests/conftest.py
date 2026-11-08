from __future__ import annotations

import pandas as pd
import pytest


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
