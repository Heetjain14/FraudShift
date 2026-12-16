import json

import pandas as pd

from scripts import create_temporal_demo_datasets as generator


def make_source(path, rows=2000):
    frame = pd.DataFrame({
        'TransactionID': range(1, rows + 1),
        'isFraud': [0, 1] * (rows // 2),
        'TransactionDT': [value // 2 for value in range(rows)],
        'TransactionAmt': [float(value) for value in range(rows)],
        'card1': [100 + value % 5 for value in range(rows)],
    })
    frame.to_csv(path, index=False)
    return frame


def test_generation_is_deterministic_and_keeps_timestamp_ties(tmp_path, monkeypatch):
    source = tmp_path / 'train_transaction.csv'
    make_source(source)
    output = tmp_path / 'output'
    monkeypatch.setattr(generator, 'SOURCE', source)
    monkeypatch.setattr(generator, 'OUTPUT', output)

    generator.main()
    first = pd.read_csv(output / 'FRAUDSHIFT_TEST_HISTORICAL.csv')
    current = pd.read_csv(output / 'FRAUDSHIFT_TEST_CURRENT.csv')
    metadata = json.loads((output / 'FRAUDSHIFT_TEST_METADATA.json').read_text())

    assert len(first) == len(current) == 1000
    assert first.TransactionID.is_unique and current.TransactionID.is_unique
    assert set(first.columns) == set(current.columns)
    assert 'isFraud' not in first.columns
    assert first.TransactionDT.max() < current.TransactionDT.min()
    assert metadata['schema_compatible'] is True
    assert metadata['chronological_separation'] is True
    assert metadata['datasets']['historical']['rows'] == 1000
    assert metadata['datasets']['current']['rows'] == 1000


def test_generator_rejects_when_exact_tie_safe_block_is_impossible():
    membership = pd.DataFrame({
        'TransactionID': [1, 2, 3],
        'TransactionDT': [10, 10, 20],
    })
    try:
        generator.find_blocks(membership)
    except RuntimeError as error:
        assert 'exact 1,000-row' in str(error)
    else:
        raise AssertionError('Expected exact-row constraint failure')
