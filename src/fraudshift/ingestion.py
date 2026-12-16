"""Bounded CSV ingestion with explicit mapping and no invented identities or labels."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FIELDS = ('transaction_id', 'timestamp', 'amount', 'currency', 'sender_id', 'receiver_id',
          'merchant_id', 'payment_method', 'device_id', 'location', 'transaction_status', 'fraud_label')
ALIASES = {
    'transaction_id': ('transaction_id', 'TransactionID', 'txn_id', 'transaction_key', 'tx_hash'),
    'timestamp': ('timestamp', 'datetime', 'transaction_time', 'created_at', 'block_timestamp'),
    'amount': ('amount', 'TransactionAmt', 'transaction_amount', 'value', 'amount_paid'),
    'currency': ('currency', 'currency_code', 'ccy'),
    'sender_id': ('sender_id', 'sender', 'from_account', 'from_address', 'payer_id'),
    'receiver_id': ('receiver_id', 'receiver', 'to_account', 'to_address', 'payee_id'),
    'merchant_id': ('merchant_id', 'merchant', 'merchant_code'),
    'payment_method': ('payment_method', 'payment_type', 'channel'),
    'device_id': ('device_id', 'device', 'device_fingerprint'),
    'location': ('location', 'country', 'region', 'ip_country'),
    'transaction_status': ('transaction_status', 'status', 'transaction_state'),
    'fraud_label': ('fraud_label', 'isFraud'),
}
ADAPTERS = {
    'generic': 'Canonical mapping; entity roles and label meaning must be confirmed by the uploader.',
    'ieee_cis': 'TransactionDT is elapsed time: choose relative interpretation and an explicit unit; no calendar origin is fabricated. card1 is not sender_id.',
    'upi_bank': 'Generic mapping for bank-style columns; no account identity inferred.',
    'crypto': 'Explicit address mapping; transaction value units and chain semantics require confirmation.',
    'banking': 'Generic banking transaction mapping; account roles and label meaning require confirmation.',
    'fintech': 'Generic fintech transaction mapping; device and merchant roles are never inferred.',
}


@dataclass
class Ingested:
    frame: pd.DataFrame
    mapping: dict
    warnings: list[str]
    ignored_columns: list[str]
    quality: dict = field(default_factory=dict)


def inspect_frame(frame):
    """Return non-destructive schema and data-quality observations for review."""
    missing = {str(column): int(frame[column].isna().sum()) for column in frame}
    return {'rows': int(len(frame)), 'columns': list(frame.columns),
            'types': {str(column): str(frame[column].dtype) for column in frame},
            'missing': missing,
            'duplicate_rows': int(frame.duplicated().sum()),
            'duplicate_transaction_id_rows': int(frame['transaction_id'].duplicated().sum())
            if 'transaction_id' in frame else None}


def read_csv(content: bytes, *, max_bytes=10 * 1024 * 1024, max_rows=10000):
    if not content or len(content) > max_bytes:
        raise ValueError('CSV is empty or exceeds the upload size limit.')
    try:
        text = content.decode('utf-8-sig')
        reader = csv.reader(io.StringIO(text), strict=True)
        header = next(reader)
        if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError('CSV headers must be nonempty and unique.')
        if len(header) > 512:
            raise ValueError('CSV exceeds the 512-column limit.')
        for number, row in enumerate(reader, 1):
            if not row: continue
            if number > max_rows or len(row) != len(header):
                raise ValueError('CSV exceeds row limit or has inconsistent column counts.')
        # String parsing preserves leading zeros and never guesses identifier types.
        frame = pd.read_csv(io.StringIO(text), dtype='string', keep_default_na=False,
                            nrows=max_rows + 1, on_bad_lines='error')
    except (UnicodeError, csv.Error, StopIteration, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError('CSV must be valid UTF-8 with a consistent header and rows.') from error
    if frame.empty or len(frame) > max_rows:
        raise ValueError(f'CSV requires 1..{max_rows} transaction rows.')
    return frame.replace(r'^\s*$', pd.NA, regex=True)


def suggest_mapping(columns):
    """Only unambiguous aliases; return ambiguity rather than guessing."""
    mapping, ambiguous = {}, {}
    for field, aliases in ALIASES.items():
        matches = [c for c in columns if c.casefold() in {a.casefold() for a in aliases}]
        if len(matches) == 1:
            mapping[field] = matches[0]
        elif matches:
            ambiguous[field] = matches
    return {'mapping': mapping, 'ambiguous': ambiguous}


def normalize(frame, mapping, *, required=('transaction_id', 'timestamp', 'amount'),
              timezone='UTC', timestamp_unit=None, timestamp_origin=None, adapter='generic',
              timestamp_interpretation='calendar'):
    if adapter not in ADAPTERS:
        raise ValueError('Unsupported adapter. Elliptic/IBM AML need dedicated semantics and are not implemented.')
    if timestamp_interpretation not in ('calendar', 'relative'):
        raise ValueError('Timestamp interpretation must be calendar or relative.')
    if set(mapping) - set(FIELDS) or set(required) - set(FIELDS):
        raise ValueError('Unknown canonical field.')
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('A source column cannot map to multiple canonical fields.')
    if set(mapping.values()) - set(frame):
        raise ValueError('Mapped source column is missing.')
    if set(required) - set(mapping):
        raise ValueError('Required mappings missing: ' + ', '.join(sorted(set(required) - set(mapping))))
    if 'transaction_id' not in mapping:
        raise ValueError('Investigation ingestion requires a transaction_id mapping.')
    result = pd.DataFrame({field: frame[source].copy() for field, source in mapping.items()})
    warnings = []
    for field in result:
        if field not in ('amount', 'fraud_label', 'timestamp'):
            result[field] = result[field].astype('string').str.strip().replace('', pd.NA)
    if result.transaction_id.isna().any() or result.transaction_id.duplicated().any():
        raise ValueError('Transaction IDs must be present and unique; duplicates are not silently dropped.')
    if result.transaction_id.str.len().gt(256).any():
        raise ValueError('Transaction IDs must be at most 256 characters.')
    for field in ('amount', 'fraud_label'):
        if field in result:
            original = result[field]
            values = pd.to_numeric(original, errors='coerce')
            if (original.notna() & values.isna()).any() or not np.isfinite(values.dropna().astype(float)).all():
                raise ValueError(f'{field} contains invalid numeric values.')
            if field == 'fraud_label' and not values.dropna().isin([0, 1]).all():
                raise ValueError('fraud_label must be 0/1 or missing; other label meanings require an adapter.')
            result[field] = values
    if 'timestamp' in result:
        original = result.timestamp
        try:
            if timestamp_interpretation == 'relative':
                if timestamp_unit not in ('s', 'ms', 'min', 'm', 'minutes', 'us', 'ns'):
                    raise ValueError('Relative timestamps require a supported numeric unit (s, ms or min).')
                if timestamp_origin not in (None, ''):
                    raise ValueError('Relative timestamps must not specify a calendar origin.')
                values = pd.to_numeric(original, errors='raise')
                numeric = values.astype(float)
                if not np.isfinite(numeric.dropna()).all():
                    raise ValueError('Relative timestamps must be finite numeric values.')
                # Keep the source elapsed values; the unit is provenance, not a
                # request to manufacture a calendar date.
                result['timestamp'] = numeric
                warnings.append(f'Relative elapsed timestamps preserved as numeric values ({timestamp_unit}); no calendar origin applied.')
            elif timestamp_unit is not None:
                if timestamp_unit not in ('s', 'ms', 'us', 'ns') or timestamp_origin in (None, ''):
                    raise ValueError('Calendar numeric timestamps require an explicit unit and origin.')
                values = pd.to_numeric(original, errors='raise')
                result['timestamp'] = pd.to_datetime(values, unit=timestamp_unit, origin=timestamp_origin, utc=True)
            else:
                if original.dropna().astype(str).str.fullmatch(r'[+-]?\d+(\.\d+)?').any():
                    raise ValueError('Numeric timestamps require an interpretation and explicit unit.')
                parsed = pd.to_datetime(original, errors='raise', format='mixed')
                if isinstance(parsed.dtype, pd.DatetimeTZDtype):
                    result['timestamp'] = parsed.dt.tz_convert('UTC')
                elif pd.api.types.is_datetime64_dtype(parsed):
                    result['timestamp'] = parsed.dt.tz_localize(timezone, ambiguous='raise', nonexistent='raise').dt.tz_convert('UTC')
                    warnings.append(f'Naive timestamps interpreted in declared timezone {timezone}.')
                else:
                    # Mixed offsets are accepted only when every nonmissing value has an offset.
                    if not original.dropna().str.contains(r'(Z|[+-]\d{2}:?\d{2})$', regex=True).all():
                        raise ValueError('Mixed aware/naive timestamps require explicit normalization.')
                    result['timestamp'] = pd.to_datetime(original, errors='raise', format='mixed', utc=True)
        except (ValueError, TypeError, OverflowError, KeyError) as error:
            raise ValueError('Invalid timestamp, timezone, unit or origin: ' + str(error)) from error
    for field in required:
        if result[field].isna().any():
            raise ValueError(f'Required field {field} has missing values.')
    if 'currency' in result:
        result['currency'] = result.currency.str.upper()
        if not result.currency.dropna().str.fullmatch('[A-Z]{3}').all():
            raise ValueError('Currency must be a three-letter code; values are not converted.')
    if 'fraud_label' in result:
        warnings.append('Uploaded labels are unverified observations, never automatically used for training.')
    if adapter == 'ieee_cis': warnings.append(ADAPTERS[adapter])
    ignored = sorted(set(frame) - set(mapping.values()))
    if ignored: warnings.append('Unmapped columns excluded from persistent storage.')
    quality = inspect_frame(result)
    quality['duplicate_transaction_id_rows'] = 0
    return Ingested(result, dict(mapping), warnings, ignored, quality)
