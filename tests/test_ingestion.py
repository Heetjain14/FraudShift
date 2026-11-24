import pandas as pd
import pytest

from fraudshift.ingestion import read_csv, normalize, suggest_mapping


def sample():
    return read_csv(b'txn_id,timestamp,amount,currency,sender,extra\n001,2025-01-01T00:00:00Z,12.5,inr,a,secret\n002,2025-01-02T00:00:00Z,-1,INR,,hidden\n')


def test_mapping_preserves_ids_optional_missing_and_excludes_unknowns():
    frame = sample()
    suggestion = suggest_mapping(frame.columns)
    result = normalize(frame, suggestion['mapping'])
    assert result.frame.transaction_id.tolist() == ['001', '002']
    assert result.frame.amount.tolist() == [12.5, -1.]
    assert result.frame.currency.tolist() == ['INR', 'INR']
    assert result.frame.sender_id.isna().sum() == 1
    assert result.ignored_columns == ['extra'] and 'extra' not in result.frame
    assert str(result.frame.timestamp.dtype) == 'datetime64[ns, UTC]'
    assert 'fraud_label' not in result.frame and 'receiver_id' not in result.frame


@pytest.mark.parametrize('csv', [b'', b'a,a\n1,2', b'a,\n1,2', b'a,b\n"broken,2', b'\xff'])
def test_invalid_csv(csv):
    with pytest.raises(ValueError): read_csv(csv)


@pytest.mark.parametrize('field,value', [('txn_id', '001'), ('amount', 'oops'),
    ('amount', 'inf'), ('timestamp', 'not-a-date'), ('currency', 'rupees')])
def test_invalid_canonical_fields(field, value):
    frame = sample(); frame.loc[1, field] = value
    with pytest.raises(ValueError): normalize(frame, suggest_mapping(frame.columns)['mapping'])


def test_ieee_elapsed_time_requires_explicit_origin_and_never_maps_card1():
    frame = read_csv(b'TransactionID,TransactionDT,TransactionAmt,isFraud,card1\n100,86400,5,1,99\n')
    mapping = suggest_mapping(frame.columns)['mapping']
    assert 'sender_id' not in mapping and 'timestamp' not in mapping
    mapping['timestamp'] = 'TransactionDT'
    with pytest.raises(ValueError): normalize(frame, mapping, adapter='ieee_cis')
    result = normalize(frame, mapping, adapter='ieee_cis', timestamp_unit='s', timestamp_origin='2020-01-01')
    assert result.frame.timestamp.iloc[0] == pd.Timestamp('2020-01-02', tz='UTC')
    assert result.frame.fraud_label.tolist() == [1]
    assert 'card1' in result.ignored_columns


def test_manual_mapping_ambiguity_custom_required_and_limits():
    assert suggest_mapping(['txn_id', 'transaction_id'])['ambiguous']['transaction_id']
    frame = read_csv(b'id,quantity\na,3\n')
    result = normalize(frame, {'transaction_id': 'id', 'amount': 'quantity'}, required=('transaction_id',))
    assert 'timestamp' not in result.frame
    with pytest.raises(ValueError): read_csv(b'a\n1\n2\n', max_rows=1)
    with pytest.raises(ValueError): normalize(frame, {'transaction_id': 'id', 'sender_id': 'id'}, required=())
    with pytest.raises(ValueError): normalize(frame, {'transaction_id': 'id'}, required=(), adapter='elliptic')


def test_missing_required_and_unmapped_labels_not_invented():
    frame = sample(); frame.loc[0, 'amount'] = pd.NA
    with pytest.raises(ValueError, match='missing'): normalize(frame, suggest_mapping(frame.columns)['mapping'])
    frame = read_csv(b'transaction_id,amount,fraud_label\nx,3,unknown\n')
    with pytest.raises(ValueError): normalize(frame, suggest_mapping(frame.columns)['mapping'], required=('transaction_id',))
