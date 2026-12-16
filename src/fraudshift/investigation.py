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

STATUSES = {'open', 'in_progress', 'pending_review', 'investigating', 'under_review', 'escalated', 'closed'}
PRIORITIES = {'low', 'normal', 'high', 'critical'}
DECISIONS = {'confirmed_fraud', 'legitimate', 'inconclusive', 'requires_investigation'}
ENTITY_FIELDS = {'sender_id', 'receiver_id', 'merchant_id', 'device_id', 'payment_method', 'location'}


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
        db.execute('PRAGMA busy_timeout=10000')
        try:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY, created TEXT NOT NULL,
                    provenance TEXT NOT NULL, rows INTEGER NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0, archived_at TEXT);
                CREATE TABLE IF NOT EXISTS transactions(dataset_id TEXT NOT NULL REFERENCES datasets(id),
                    transaction_id TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(dataset_id, transaction_id));
                CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    status TEXT NOT NULL, priority TEXT NOT NULL DEFAULT 'normal', created TEXT NOT NULL, owner TEXT NOT NULL,
                    archived INTEGER NOT NULL DEFAULT 0, archived_at TEXT, updated TEXT NOT NULL DEFAULT '');
                CREATE TABLE IF NOT EXISTS assignments(case_id TEXT REFERENCES cases(id),
                    dataset_id TEXT, transaction_id TEXT, PRIMARY KEY(case_id,dataset_id,transaction_id),
                    FOREIGN KEY(dataset_id,transaction_id) REFERENCES transactions(dataset_id,transaction_id));
                CREATE TABLE IF NOT EXISTS case_entities(case_id TEXT REFERENCES cases(id),
                    field TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY(case_id,field,value));
                CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL, action TEXT NOT NULL, case_id TEXT, payload TEXT NOT NULL,
                    previous_hash TEXT NOT NULL, hash TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                    BEGIN SELECT RAISE(ABORT, 'audit events are append only'); END;
                CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                    BEGIN SELECT RAISE(ABORT, 'audit events are append only'); END;
            ''')
            columns = {row['name'] for row in db.execute('PRAGMA table_info(cases)')}
            if 'priority' not in columns:
                db.execute("ALTER TABLE cases ADD COLUMN priority TEXT NOT NULL DEFAULT 'normal'")
            if 'archived' not in columns:
                db.execute("ALTER TABLE cases ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            if 'archived_at' not in columns:
                db.execute("ALTER TABLE cases ADD COLUMN archived_at TEXT")
            if 'updated' not in columns:
                db.execute("ALTER TABLE cases ADD COLUMN updated TEXT NOT NULL DEFAULT ''")
            db.execute("UPDATE cases SET updated=created WHERE updated='' OR updated IS NULL")
            # Finish additive migrations before callers begin their own immediate transaction.
            db.commit()
            dataset_columns = {row['name'] for row in db.execute('PRAGMA table_info(datasets)')}
            if 'archived' not in dataset_columns:
                db.execute("ALTER TABLE datasets ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            if 'archived_at' not in dataset_columns:
                db.execute("ALTER TABLE datasets ADD COLUMN archived_at TEXT")
            db.commit()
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
            db.execute('INSERT INTO datasets(id,created,provenance,rows,archived,archived_at) VALUES(?,?,?,?,0,NULL)',
                       (identifier, _now(), _json(provenance), len(frame)))
            db.executemany('INSERT INTO transactions VALUES(?,?,?)',
                           [(identifier, str(row['transaction_id']), _json(row)) for row in records])
            self._event(db, actor, 'dataset_ingested', {'dataset_id': identifier, 'rows': len(frame),
                                                       'source_sha256': provenance['source_sha256']})
        return identifier

    def datasets(self, *, include_archived=True):
        with self.connect() as db:
            result = []
            query = 'SELECT * FROM datasets'
            if not include_archived:
                query += ' WHERE archived=0'
            query += ' ORDER BY created DESC'
            for row in db.execute(query):
                item = dict(row) | {'provenance': json.loads(row['provenance'])}
                item['archived'] = bool(item.get('archived', 0))
                assignments = db.execute('SELECT COUNT(*) AS count, COUNT(DISTINCT case_id) AS cases '
                                         'FROM assignments WHERE dataset_id=?', (row['id'],)).fetchone()
                audit_events = db.execute("SELECT COUNT(*) AS count FROM events WHERE instr(payload, ?) > 0",
                                          (row['id'],)).fetchone()['count']
                item['usage'] = {
                    'transaction_rows': int(row['rows']),
                    'assigned_transactions': int(assignments['count']),
                    'referenced_cases': int(assignments['cases']),
                    'audit_events': int(audit_events),
                    'comparison_history': 0,
                    'comparison_history_note': 'Dataset comparisons are not persisted by the current backend.',
                    'referenced': bool(assignments['count'] or audit_events),
                }
                result.append(item)
            return result

    def archive_dataset(self, identifier, actor):
        """Soft-archive a registration without deleting rows, files, cases, or audit history."""
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT archived FROM datasets WHERE id=?', (identifier,)).fetchone()
            if not row: raise KeyError('Dataset not found.')
            if row['archived']:
                return False
            db.execute('UPDATE datasets SET archived=1, archived_at=? WHERE id=?', (_now(), identifier))
            self._event(db, actor, 'dataset_archived', {'dataset_id': identifier})
            return True

    def restore_dataset(self, identifier, actor):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT archived FROM datasets WHERE id=?', (identifier,)).fetchone()
            if not row: raise KeyError('Dataset not found.')
            if not row['archived']:
                return False
            db.execute('UPDATE datasets SET archived=0, archived_at=NULL WHERE id=?', (identifier,))
            self._event(db, actor, 'dataset_restored', {'dataset_id': identifier})
            return True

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

    def create_case(self, title, actor, priority='normal', *, dataset_id=None, transaction_id=None, note=None):
        title = title.strip()
        if not 1 <= len(title) <= 200: raise ValueError('Case title must be 1..200 characters.')
        if priority not in PRIORITIES: raise ValueError('Invalid case priority.')
        identifier = 'case-' + uuid4().hex
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if (dataset_id is None) != (transaction_id is None):
                raise ValueError('Dataset and transaction must be provided together.')
            if dataset_id is not None and not db.execute('SELECT 1 FROM transactions WHERE dataset_id=? AND transaction_id=?',
                                                          (dataset_id, transaction_id)).fetchone():
                raise KeyError('Transaction not found.')
            if note is not None and (not note.strip() or len(note) > 4000):
                raise ValueError('Note must be 1..4000 characters.')
            now = _now()
            db.execute('INSERT INTO cases(id,title,status,priority,created,owner,archived,archived_at,updated) VALUES(?,?,?,?,?,?,0,NULL,?)',
                       (identifier, title, 'open', priority, now, actor, now))
            self._event(db, actor, 'case_created', {'title': title, 'priority': priority}, identifier)
            if dataset_id is not None:
                db.execute('INSERT INTO assignments VALUES(?,?,?)', (identifier, dataset_id, transaction_id))
                self._event(db, actor, 'assign', {'dataset_id': dataset_id, 'transaction_id': transaction_id}, identifier)
            if note is not None:
                self._event(db, actor, 'note', {'text': note.strip()}, identifier)
        return identifier

    def cases(self, *, include_archived=True):
        with self.connect() as db:
            query = 'SELECT c.*, (SELECT COUNT(*) FROM assignments a WHERE a.case_id=c.id) AS transaction_count FROM cases c'
            if not include_archived:
                query += ' WHERE c.archived=0'
            query += ' ORDER BY c.created DESC'
            return [dict(row) | {'archived': bool(row['archived'])} for row in db.execute(query)]

    def case(self, identifier):
        with self.connect() as db:
            row = db.execute('SELECT * FROM cases WHERE id=?', (identifier,)).fetchone()
            if not row: raise KeyError('Case not found.')
            return dict(row) | {'transactions': [dict(r) for r in db.execute(
                'SELECT dataset_id,transaction_id FROM assignments WHERE case_id=?', (identifier,))],
                'entities': [dict(r) for r in db.execute(
                    'SELECT field,value FROM case_entities WHERE case_id=? ORDER BY field,value', (identifier,))],
                'history': [dict(r) | {'payload': json.loads(r['payload'])} for r in db.execute(
                    'SELECT * FROM events WHERE case_id=? ORDER BY seq', (identifier,))]}

    def act(self, identifier, actor, action, *, text=None, dataset_id=None, transaction_id=None):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM cases WHERE id=?', (identifier,)).fetchone():
                raise KeyError('Case not found.')
            now = _now()
            if action == 'status':
                if text not in STATUSES: raise ValueError('Invalid case status.')
                db.execute('UPDATE cases SET status=?, updated=? WHERE id=?', (text, now, identifier))
                payload = {'status': text}
            elif action == 'priority':
                if text not in PRIORITIES: raise ValueError('Invalid case priority.')
                db.execute('UPDATE cases SET priority=?, updated=? WHERE id=?', (text, now, identifier))
                payload = {'priority': text}
            elif action == 'owner':
                if not text or not text.strip() or len(text.strip()) > 100:
                    raise ValueError('A bounded analyst owner is required.')
                db.execute('UPDATE cases SET owner=?, updated=? WHERE id=?', (text.strip(), now, identifier))
                payload = {'owner': text.strip()}
            elif action == 'note':
                if not text or not text.strip() or len(text) > 4000: raise ValueError('Note must be 1..4000 characters.')
                payload = {'text': text.strip()}
            elif action == 'link_entity':
                if dataset_id is None or transaction_id is None:
                    raise ValueError('Entity field and value are required.')
                if dataset_id not in ENTITY_FIELDS or not str(transaction_id).strip() or len(str(transaction_id)) > 256:
                    raise ValueError('Invalid entity link.')
                db.execute('INSERT OR IGNORE INTO case_entities VALUES(?,?,?)',
                           (identifier, dataset_id, str(transaction_id).strip()))
                payload = {'field': dataset_id, 'value': str(transaction_id).strip()}
            elif action in ('assign', 'feedback'):
                if not db.execute('SELECT 1 FROM transactions WHERE dataset_id=? AND transaction_id=?',
                                  (dataset_id, transaction_id)).fetchone():
                    raise KeyError('Transaction not found.')
                payload = {'dataset_id': dataset_id, 'transaction_id': transaction_id}
                if action == 'assign':
                    try:
                        db.execute('INSERT INTO assignments VALUES(?,?,?)', (identifier, dataset_id, transaction_id))
                    except sqlite3.IntegrityError as error:
                        raise ValueError('Transaction is already assigned to this case.') from error
                else:
                    if not db.execute('SELECT 1 FROM assignments WHERE case_id=? AND dataset_id=? AND transaction_id=?',
                                      (identifier, dataset_id, transaction_id)).fetchone():
                        raise ValueError('Assign the transaction to this case before recording feedback.')
                    if text not in DECISIONS: raise ValueError('Invalid review decision.')
                    payload.update(decision=text, ground_truth=False, use_for_training=False)
            elif action == 'unassign':
                if not dataset_id or not transaction_id:
                    raise ValueError('Dataset and transaction are required.')
                deleted = db.execute('DELETE FROM assignments WHERE case_id=? AND dataset_id=? AND transaction_id=?',
                                     (identifier, dataset_id, transaction_id)).rowcount
                if not deleted:
                    raise ValueError('Transaction is not assigned to this case.')
                payload = {'dataset_id': dataset_id, 'transaction_id': transaction_id}
            elif action == 'archive':
                db.execute('UPDATE cases SET archived=1, archived_at=?, updated=? WHERE id=?', (now, now, identifier))
                payload = {'description': 'Case archived by analyst'}
            elif action == 'restore':
                db.execute('UPDATE cases SET archived=0, archived_at=NULL, updated=? WHERE id=?', (now, identifier))
                payload = {'restored': True}
            else: raise ValueError('Invalid analyst action.')
            audit_action = {
                'owner': 'case_owner_changed', 'unassign': 'transaction_unassigned',
                'archive': 'case_archived', 'restore': 'case_restored',
            }.get(action, action)
            self._event(db, actor, audit_action, payload, identifier)

    def related_transactions(self, dataset_id, transaction_id, *, limit=100):
        if not 1 <= limit <= 1000: raise ValueError('Invalid limit.')
        with self.connect() as db:
            row = db.execute('SELECT payload FROM transactions WHERE dataset_id=? AND transaction_id=?',
                             (dataset_id, transaction_id)).fetchone()
            if not row: raise KeyError('Transaction not found.')
            target = json.loads(row['payload'])
            clauses, values = [], []
            for field in sorted(ENTITY_FIELDS):
                value = target.get(field)
                if value is not None and str(value).strip():
                    clauses.append("json_extract(payload, '$.' || ?) = ?")
                    values.extend([field, value])
            if not clauses: return []
            query = ('SELECT transaction_id,payload FROM transactions WHERE dataset_id=? '
                     'AND transaction_id<>? AND (' + ' OR '.join(clauses) + ') ORDER BY transaction_id LIMIT ?')
            rows = db.execute(query, [dataset_id, transaction_id, *values, limit])
            return [json.loads(item['payload']) | {'transaction_id': item['transaction_id']} for item in rows]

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

    def health(self):
        """Read-only SQLite integrity/status check for readiness diagnostics."""
        try:
            with self.connect() as db:
                integrity = db.execute('PRAGMA integrity_check').fetchone()[0]
                tables = {row['name'] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            return {'ok': integrity == 'ok', 'integrity': integrity, 'tables': sorted(tables),
                    'path': str(self.path)}
        except (OSError, sqlite3.Error) as error:
            return {'ok': False, 'integrity': 'unavailable', 'error_type': type(error).__name__,
                    'path': str(self.path)}
