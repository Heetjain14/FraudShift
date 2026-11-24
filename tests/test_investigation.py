import sqlite3

import pandas as pd
import pytest

from fraudshift.investigation import InvestigationStore


def test_cases_feedback_are_persistent_audited_and_not_training_truth(tmp_path):
    path = tmp_path / 'review.sqlite'
    store = InvestigationStore(path)
    data = store.ingest(pd.DataFrame({'transaction_id': ['01', '02'], 'amount': [3., 9.]}),
                        {'source_sha256': 'abc'}, 'analyst-a')
    case = store.create_case('Review payment cluster', 'analyst-a')
    store.act(case, 'analyst-a', 'assign', dataset_id=data, transaction_id='01')
    store.act(case, 'analyst-b', 'note', text='Need bank confirmation')
    store.act(case, 'analyst-b', 'feedback', dataset_id=data, transaction_id='01', text='confirmed_fraud')
    store.act(case, 'analyst-b', 'status', text='investigating')
    other = InvestigationStore(path)
    detail = other.case(case)
    assert detail['status'] == 'investigating'
    assert detail['transactions'] == [{'dataset_id': data, 'transaction_id': '01'}]
    feedback = next(e for e in detail['history'] if e['action'] == 'feedback')
    assert feedback['actor'] == 'analyst-b' and feedback['timestamp']
    assert feedback['payload']['ground_truth'] is False
    assert feedback['payload']['use_for_training'] is False
    assert 'fraud_label' not in other.transactions(data)[0]
    assert other.verify_audit()['events'] == 6
    with other.connect() as db:
        with pytest.raises(sqlite3.IntegrityError): db.execute('DELETE FROM events')


def test_bad_actions_rollback_and_unknown_transactions_rejected(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    case = store.create_case('case', 'alice')
    with pytest.raises(KeyError): store.act(case, 'alice', 'assign', dataset_id='missing', transaction_id='x')
    with pytest.raises(ValueError): store.act(case, 'alice', 'status', text='fake')
    assert store.verify_audit()['events'] == 1
    assert store.case(case)['status'] == 'open'
    data = store.ingest(pd.DataFrame({'transaction_id': ['x']}), {'source_sha256': 'a'}, 'alice')
    with pytest.raises(ValueError): store.act(case, 'alice', 'feedback', dataset_id=data, transaction_id='x', text='legitimate')
    assert store.transactions(data, query="x' OR 1=1 --") == []


def test_audit_verifier_detects_tampering_even_if_triggers_removed(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    store.create_case('case', 'alice')
    with store.connect() as db:
        db.execute('DROP TRIGGER events_no_update')
        db.execute("UPDATE events SET actor='attacker'")
    with pytest.raises(ValueError, match='integrity'): store.verify_audit()
