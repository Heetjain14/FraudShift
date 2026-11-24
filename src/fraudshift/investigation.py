"""SQLite local investigation store. Analyst feedback never becomes training labels."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import pandas as pd

STATUSES = {'open', 'investigating', 'closed'}
DECISIONS = {'confirmed_fraud', 'legitimate', 'requires_investigation'}


def _now(): return datetime.now(timezone.utc).isoformat()


def _json(value): return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


class InvestigationStore:
    def __init__(self, path): self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, created TEXT NOT NULL,
                    provenance TEXT NOT NULL, rows INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS transactions(dataset_id TEXT NOT NULL REFERENCES datasets(id),
                    transaction_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(dataset_id, transaction_id));
                CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    status TEXT NOT NULL, created TEXT NOT NULL, owner TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS assignments(case_id TEXT REFERENCES cases(id),
                    dataset_id TEXT, transaction_id TEXT, PRIMARY KEY(case_id,dataset_id,transaction_id),
                    FOREIGN KEY(dataset_id,transaction_id) REFERENCES transactions(dataset_id,transaction_id));
                CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL, action TEXT NOT NULL, case_id TEXT, payload TEXT NOT NULL,
                    previous_hash TEXT NOT NULL, hash TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                    BEGIN SELECT RAISE(ABORT, 'audit events are append only'); END;
                CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                    BEGIN SELECT RAISE(ABORT, 'audit events are append only'); END;
            ''')
            yield db
            db.commit()
        except BaseException:
            db.rollback(); raise
        finally: db.close()

    @staticmethod
    def _event(db, actor, action, payload, case_id=None):
        if not actor or len(actor) > 100: raise ValueError('A bounded analyst identity is required.')
        # All writes take an immediate transaction before reading the chain head.
        previous = db.execute('SELECT hash FROM events ORDER BY seq DESC LIMIT 1').fetchone()
        event = {'timestamp': _now(), 'actor': actor, 'action': action, 'case_id': case_id,
                 'payload': _json(payload), 'previous_hash': previous['hash'] if previous else '0' * 64}
        digest = hashlib.sha256(_json(event).encode()).hexdigest()
        db.execute('INSERT INTO events(timestamp,actor,action,case_id,payload,previous_hash,hash) VALUES(?,?,?,?,?,?,?)',
                   (*event.values(), digest))

    def ingest(self, frame, provenance, actor):
        if frame.empty or frame.transaction_id.isna().any() or frame.transaction_id.duplicated().any():
            raise ValueError('Transactions require unique nonmissing IDs.')
        identifier = 'data-' + uuid4().hex
        records = json.loads(frame.to_json(orient='records', date_format='iso'))
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT INTO datasets VALUES(?,?,?,?)', (identifier, _now(), _json(provenance), len(frame)))
            db.executemany('INSERT INTO transactions VALUES(?,?,?)',
                           [(identifier, str(row['transaction_id']), _json(row)) for row in records])
            self._event(db, actor, 'dataset_ingested', {'dataset_id': identifier, 'rows': len(frame),
                                                       'source_sha256': provenance['source_sha256']})
        return identifier

    def datasets(self):
        with self.connect() as db:
            return [dict(row) | {'provenance': json.loads(row['provenance'])}
                    for row in db.execute('SELECT * FROM datasets ORDER BY created DESC')]

    def transactions(self, dataset_id, *, query='', limit=100, offset=0):
        if not 1 <= limit <= 10000 or offset < 0: raise ValueError('Invalid pagination.')
        with self.connect() as db:
            if not db.execute('SELECT 1 FROM datasets WHERE id=?', (dataset_id,)).fetchone():
                raise KeyError('Dataset not found.')
            # Search literal transaction ID substrings; no user-supplied SQL or wildcard expansion.
            rows = db.execute('SELECT payload FROM transactions WHERE dataset_id=? AND instr(transaction_id,?)>0 '
                              'ORDER BY transaction_id LIMIT ? OFFSET ?', (dataset_id, query, limit, offset))
            return [json.loads(row['payload']) for row in rows]

    def frame(self, dataset_id):
        return pd.DataFrame(self.transactions(dataset_id, limit=10000))

    def create_case(self, title, actor):
        title = title.strip()
        if not 1 <= len(title) <= 200: raise ValueError('Case title must be 1..200 characters.')
        identifier = 'case-' + uuid4().hex
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT INTO cases VALUES(?,?,?,?,?)', (identifier, title, 'open', _now(), actor))
            self._event(db, actor, 'case_created', {'title': title}, identifier)
        return identifier

    def cases(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT * FROM cases ORDER BY created DESC')]

    def case(self, identifier):
        with self.connect() as db:
            row = db.execute('SELECT * FROM cases WHERE id=?', (identifier,)).fetchone()
            if not row: raise KeyError('Case not found.')
            return dict(row) | {'transactions': [dict(r) for r in db.execute(
                'SELECT dataset_id,transaction_id FROM assignments WHERE case_id=?', (identifier,))],
                'history': [dict(r) | {'payload': json.loads(r['payload'])} for r in db.execute(
                    'SELECT * FROM events WHERE case_id=? ORDER BY seq', (identifier,))]}

    def act(self, identifier, actor, action, *, text=None, dataset_id=None, transaction_id=None):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM cases WHERE id=?', (identifier,)).fetchone():
                raise KeyError('Case not found.')
            if action == 'status':
                if text not in STATUSES: raise ValueError('Invalid case status.')
                db.execute('UPDATE cases SET status=? WHERE id=?', (text, identifier))
                payload = {'status': text}
            elif action == 'note':
                if not text or not text.strip() or len(text) > 4000: raise ValueError('Note must be 1..4000 characters.')
                payload = {'text': text.strip()}
            elif action in ('assign', 'feedback'):
                if not db.execute('SELECT 1 FROM transactions WHERE dataset_id=? AND transaction_id=?',
                                  (dataset_id, transaction_id)).fetchone():
                    raise KeyError('Transaction not found.')
                payload = {'dataset_id': dataset_id, 'transaction_id': transaction_id}
                if action == 'assign':
                    db.execute('INSERT OR IGNORE INTO assignments VALUES(?,?,?)', (identifier, dataset_id, transaction_id))
                else:
                    if not db.execute('SELECT 1 FROM assignments WHERE case_id=? AND dataset_id=? AND transaction_id=?',
                                      (identifier, dataset_id, transaction_id)).fetchone():
                        raise ValueError('Assign the transaction to this case before recording feedback.')
                    if text not in DECISIONS: raise ValueError('Invalid review decision.')
                    payload.update(decision=text, ground_truth=False, use_for_training=False)
            else: raise ValueError('Invalid analyst action.')
            self._event(db, actor, action, payload, identifier)

    def verify_audit(self):
        previous, count = '0' * 64, 0
        with self.connect() as db:
            for row in db.execute('SELECT * FROM events ORDER BY seq'):
                event = {k: row[k] for k in ('timestamp', 'actor', 'action', 'case_id', 'payload', 'previous_hash')}
                if row['previous_hash'] != previous or hashlib.sha256(_json(event).encode()).hexdigest() != row['hash']:
                    raise ValueError('Audit chain integrity failure.')
                previous = row['hash']; count += 1
        return {'verified': True, 'events': count, 'head_sha256': previous,
                'limitation': 'Local tamper evidence; not protection against a database administrator rewriting the whole chain.'}
