import pandas as pd
import pytest

from fraudshift.ingestion import read_csv, normalize, suggest_mapping, inspect_frame, ADAPTERS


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


def test_ieee_elapsed_time_supports_seconds_without_origin_and_never_maps_card1():
    frame = read_csv(b'TransactionID,TransactionDT,TransactionAmt,isFraud,card1\n100,86400,5,1,99\n')
    mapping = suggest_mapping(frame.columns)['mapping']
    assert 'sender_id' not in mapping and 'timestamp' not in mapping
    mapping['timestamp'] = 'TransactionDT'
    result = normalize(frame, mapping, adapter='ieee_cis', timestamp_interpretation='relative', timestamp_unit='s')
    assert result.frame.timestamp.iloc[0] == 86400
    assert not isinstance(result.frame.timestamp.iloc[0], pd.Timestamp)
    assert result.frame.fraud_label.tolist() == [1]
    assert 'card1' in result.ignored_columns


def test_relative_timestamp_requires_unit_and_rejects_calendar_origin():
    frame = read_csv(b'TransactionID,TransactionDT,TransactionAmt\n100,86400,5\n')
    mapping = {'transaction_id': 'TransactionID', 'timestamp': 'TransactionDT', 'amount': 'TransactionAmt'}
    with pytest.raises(ValueError, match='Relative timestamps require'):
        normalize(frame, mapping, adapter='ieee_cis', timestamp_interpretation='relative')
    with pytest.raises(ValueError, match='must not specify'):
        normalize(frame, mapping, adapter='ieee_cis', timestamp_interpretation='relative',
                  timestamp_unit='s', timestamp_origin='2020-01-01')


def test_calendar_numeric_timestamp_requires_valid_origin_and_never_fabricates_relative_dates():
    frame = read_csv(b'id,time,amount\n001,86400,5\n')
    mapping = {'transaction_id': 'id', 'timestamp': 'time', 'amount': 'amount'}
    calendar = normalize(frame, mapping, timestamp_interpretation='calendar', timestamp_unit='s',
                         timestamp_origin='2020-01-01')
    assert calendar.frame.timestamp.iloc[0] == pd.Timestamp('2020-01-02', tz='UTC')
    with pytest.raises(ValueError, match='Invalid timestamp'):
        normalize(frame, mapping, timestamp_interpretation='calendar', timestamp_unit='s',
                  timestamp_origin='not-a-date')
    relative = normalize(frame, mapping, timestamp_interpretation='relative', timestamp_unit='min')
    assert relative.frame.timestamp.iloc[0] == 86400
    assert not relative.frame.timestamp.astype(str).str.contains('2020|UTC').any()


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


@pytest.mark.parametrize('adapter, csv, mapping', [
    ('banking', b'id,created_at,amount_paid,ccy,from_account,to_account\n001,2025-01-01T00:00:00Z,12.5,USD,A,B\n',
     {'transaction_id': 'id', 'timestamp': 'created_at', 'amount': 'amount_paid', 'currency': 'ccy', 'sender_id': 'from_account', 'receiver_id': 'to_account'}),
    ('fintech', b'transaction_key,datetime,value,currency_code,payer_id,payee_id\n001,2025-01-01T00:00:00Z,12.5,USD,A,B\n',
     {'transaction_id': 'transaction_key', 'timestamp': 'datetime', 'amount': 'value', 'currency': 'currency_code', 'sender_id': 'payer_id', 'receiver_id': 'payee_id'}),
    ('crypto', b'tx_hash,block_timestamp,value,ccy,from_address,to_address\n001,2025-01-01T00:00:00Z,12.5,BTC,A,B\n',
     {'transaction_id': 'tx_hash', 'timestamp': 'block_timestamp', 'amount': 'value', 'currency': 'ccy', 'sender_id': 'from_address', 'receiver_id': 'to_address'}),
])
def test_adapters_normalize_equivalent_transactions(adapter, csv, mapping):
    result = normalize(read_csv(csv), mapping, adapter=adapter)
    assert result.frame.transaction_id.tolist() == ['001']
    assert result.frame.amount.tolist() == [12.5]
    assert result.frame.sender_id.tolist() == ['A'] and result.frame.receiver_id.tolist() == ['B']


def test_quality_profile_reports_types_missing_duplicates_without_inventing_fields():
    frame = read_csv(b'txn_id,timestamp,amount,unknown\n001,2025-01-01T00:00:00Z,3,secret\n002,,4,secret\n')
    quality = inspect_frame(frame)
    assert quality['rows'] == 2 and quality['missing']['timestamp'] == 1
    assert quality['duplicate_rows'] == 0 and 'unknown' in quality['columns']
    assert {'banking', 'fintech', 'crypto'} <= set(ADAPTERS)
