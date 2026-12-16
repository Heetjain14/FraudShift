import json
import logging
import sqlite3

from fastapi.testclient import TestClient

from fraudshift.api import create_app
from fraudshift.investigation import InvestigationStore
from fraudshift.observability import JsonFormatter, configure_logging


class Stub:
    def health(self): return {'status': 'ok', 'models': {}}


def test_public_readiness_reports_database_and_health(tmp_path):
    client = TestClient(create_app(tmp_path, service=Stub(), credentials={}))
    response = client.get('/api/readiness')
    assert response.status_code == 200
    payload = response.json()
    assert payload['status'] == 'ready' and payload['database']['ok']
    assert client.get('/api/health').status_code == 200


def test_invalid_log_level_fails_closed(monkeypatch):
    monkeypatch.setenv('FRAUDSHIFT_LOG_LEVEL', 'TRACE')
    try:
        configure_logging()
    except ValueError as error:
        assert 'FRAUDSHIFT_LOG_LEVEL' in str(error)
    else:
        raise AssertionError('invalid log level was accepted')


def test_structured_log_contains_no_credentials():
    record = logging.LogRecord('fraudshift.access', logging.INFO, '', 0, 'request_complete', (), None)
    record.event = 'request_complete'; record.request_id = 'abc'; record.status = 200
    rendered = JsonFormatter().format(record)
    payload = json.loads(rendered)
    assert payload['event'] == 'request_complete' and 'token' not in rendered.lower()


def test_legacy_database_migrates_without_loss(tmp_path):
    path = tmp_path / 'legacy.sqlite'
    db = sqlite3.connect(path)
    db.executescript('''
      CREATE TABLE cases(id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL,
                         created TEXT NOT NULL, owner TEXT NOT NULL);
      INSERT INTO cases VALUES('case-old','Historical','open','2025-01-01T00:00:00+00:00','alice');
    ''')
    db.commit(); db.close()
    store = InvestigationStore(path)
    cases = store.cases()
    assert cases[0]['id'] == 'case-old' and cases[0]['priority'] == 'normal'
    created = store.create_case('New', 'alice', priority='high')
    assert store.case(created)['priority'] == 'high'
    assert store.verify_audit()['verified']
