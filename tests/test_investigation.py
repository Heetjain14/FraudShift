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


def test_related_transactions_case_priority_entities_and_decisions(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    data = store.ingest(pd.DataFrame({
        'transaction_id': ['a', 'b', 'c'], 'sender_id': ['s', 's', 'x'],
        'receiver_id': ['r', 'q', 'r'], 'amount': [1., 8., 3.]}), {'source_sha256': 'a'}, 'alice')
    assert [row['transaction_id'] for row in store.related_transactions(data, 'a')] == ['b', 'c']
    case = store.create_case('Escalate', 'alice', priority='high')
    store.act(case, 'alice', 'link_entity', dataset_id='sender_id', transaction_id='s')
    store.act(case, 'alice', 'assign', dataset_id=data, transaction_id='a')
    store.act(case, 'alice', 'feedback', dataset_id=data, transaction_id='a', text='inconclusive')
    store.act(case, 'alice', 'status', text='escalated')
    detail = store.case(case)
    assert detail['priority'] == 'high' and detail['status'] == 'escalated'
    assert detail['entities'] == [{'field': 'sender_id', 'value': 's'}]


def test_dataset_usage_reports_case_and_audit_references_without_cleanup(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    data = store.ingest(pd.DataFrame({'transaction_id': ['a']}), {'source_sha256': 'hash-a'}, 'alice')
    case = store.create_case('Keep evidence', 'alice')
    store.act(case, 'alice', 'assign', dataset_id=data, transaction_id='a')
    entry = next(item for item in store.datasets() if item['id'] == data)
    assert entry['usage']['assigned_transactions'] == 1
    assert entry['usage']['referenced_cases'] == 1
    assert entry['usage']['referenced'] is True
    assert entry['usage']['comparison_history'] == 0
    assert 'not persisted' in entry['usage']['comparison_history_note']


def test_dataset_archive_is_soft_audited_and_preserves_references(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    data = store.ingest(pd.DataFrame({'transaction_id': ['a']}), {'source_sha256': 'hash-a'}, 'alice')
    case = store.create_case('Retain evidence', 'alice')
    store.act(case, 'alice', 'assign', dataset_id=data, transaction_id='a')
    assert store.archive_dataset(data, 'alice') is True
    assert store.datasets(include_archived=False) == []
    archived = store.datasets(include_archived=True)[0]
    assert archived['archived'] is True
    assert archived['usage']['referenced_cases'] == 1
    assert store.transactions(data)[0]['transaction_id'] == 'a'
    assert store.case(case)['transactions'] == [{'dataset_id': data, 'transaction_id': 'a'}]
    assert store.archive_dataset(data, 'alice') is False
    assert store.restore_dataset(data, 'alice') is True
    assert store.datasets(include_archived=False)[0]['id'] == data
    actions = [entry['action'] for entry in store.case(case)['history']]
    assert 'dataset_archived' not in actions
    assert store.verify_audit()['events'] == 5


def test_case_archive_restore_unassign_owner_and_history_preserve_transaction(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    data = store.ingest(pd.DataFrame({'transaction_id': ['a']}), {'source_sha256': 'hash-a'}, 'alice')
    case = store.create_case('Lifecycle', 'alice')
    store.act(case, 'alice', 'assign', dataset_id=data, transaction_id='a')
    store.act(case, 'alice', 'owner', text='bob')
    store.act(case, 'alice', 'archive', text='duplicate draft')
    assert store.cases(include_archived=False) == []
    assert store.case(case)['archived'] == 1
    store.act(case, 'alice', 'restore')
    store.act(case, 'alice', 'unassign', dataset_id=data, transaction_id='a', text='review complete')
    detail = store.case(case)
    assert detail['owner'] == 'bob' and detail['transactions'] == []
    assert store.transactions(data)[0]['transaction_id'] == 'a'
    actions = [entry['action'] for entry in detail['history']]
    assert actions[-2:] == ['case_restored', 'transaction_unassigned']


def test_create_case_with_transaction_is_atomic_and_audited(tmp_path):
    store = InvestigationStore(tmp_path / 'review.sqlite')
    data = store.ingest(pd.DataFrame({'transaction_id': ['a']}), {'source_sha256': 'hash-a'}, 'alice')
    case = store.create_case('Atomic review', 'alice', dataset_id=data, transaction_id='a', note='Initial review')
    detail = store.case(case)
    assert detail['transactions'] == [{'dataset_id': data, 'transaction_id': 'a'}]
    assert [event['action'] for event in detail['history']] == ['case_created', 'assign', 'note']
    with pytest.raises(KeyError):
        store.create_case('No empty case', 'alice', dataset_id=data, transaction_id='missing')
    assert len(store.cases()) == 1
