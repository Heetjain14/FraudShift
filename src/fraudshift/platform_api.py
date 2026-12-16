"""Investigation endpoints mounted into the existing FastAPI application."""
from datetime import datetime, timezone
import hashlib
import io
import json

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field, ConfigDict

from fraudshift.access import analyst
from fraudshift.ingestion import ADAPTERS, FIELDS, read_csv, suggest_mapping, normalize, inspect_frame
from fraudshift.intelligence import emerging_report, ReferenceAnomalyDetector, IsolationForestAnomalyDetector
from fraudshift.investigation import InvestigationStore, ENTITY_FIELDS, PRIORITIES, STATUSES
from fraudshift.experiments.provenance import sha256_file


class CaseCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str = Field(min_length=1, max_length=200)
    priority: str = Field(default='normal', pattern='^(low|normal|high|critical)$')
    dataset_id: str | None = Field(default=None, max_length=100)
    transaction_id: str | None = Field(default=None, max_length=256)
    note: str | None = Field(default=None, max_length=4000)


class CaseAction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: str = Field(pattern='^(status|priority|owner|note|assign|unassign|link_entity|feedback)$')
    text: str | None = Field(default=None, max_length=4000)
    dataset_id: str | None = Field(default=None, max_length=100)
    transaction_id: str | None = Field(default=None, max_length=256)


class Compare(BaseModel):
    model_config = ConfigDict(extra='forbid')
    reference_id: str = Field(max_length=100)
    current_id: str = Field(max_length=100)
    entity_field: str = Field(default='sender_id', pattern='^(sender_id|receiver_id|merchant_id|device_id)$')
    anomaly: bool = False
    anomaly_method: str = Field(default='mad', pattern='^(mad|isolation_forest)$')


def attach_platform(app, root, inference, max_bytes, max_rows):
    store = InvestigationStore(root / 'data/processed/investigation.sqlite3')
    app.state.investigation_store = store
    router = APIRouter(prefix='/api/investigation', tags=['investigation'])

    def safe(call):
        try: return call()
        except KeyError as error: raise HTTPException(404, detail=str(error.args[0])) from error
        except (ValueError, TypeError) as error: raise HTTPException(422, detail=str(error)) from error
        except RuntimeError as error: raise HTTPException(503, detail=str(error)) from error

    async def csv_content(file):
        if not file.filename or not file.filename.lower().endswith('.csv'):
            raise HTTPException(422, detail='Upload a CSV file.')
        content = await file.read(max_bytes + 1)
        if len(content) > max_bytes: raise HTTPException(413, detail='Upload exceeds size limit.')
        return content, safe(lambda: read_csv(content, max_bytes=max_bytes, max_rows=max_rows))

    @router.get('/schema')
    def schema():
        return {'fields': FIELDS, 'adapters': ADAPTERS, 'default_required': ['transaction_id', 'timestamp', 'amount'],
                'unsupported': ['elliptic', 'ibm_aml'], 'timestamp_default_timezone': 'UTC',
                'timestamp_interpretations': {'calendar': 'Calendar date/time; numeric values require a unit and origin.',
                                              'relative': 'Elapsed numeric time; preserves source values and does not require an origin.'},
                'relative_timestamp_units': ['s', 'ms', 'min'],
                'case_statuses': sorted(STATUSES), 'case_priorities': sorted(PRIORITIES),
                'entity_fields': sorted(ENTITY_FIELDS)}

    @router.post('/inspect')
    async def inspect(file: UploadFile = File(...)):
        _, frame = await csv_content(file)
        return {**inspect_frame(frame), **suggest_mapping(frame.columns)}

    @router.post('/datasets')
    async def ingest(file: UploadFile = File(...), mapping: str = Form(...),
                     adapter: str = Form('generic'), declared_timezone: str = Form('UTC'),
                     timestamp_interpretation: str = Form('calendar'),
                     timestamp_unit: str | None = Form(None), timestamp_origin: str | None = Form(None),
                     model: str | None = Form(None), actor: str = Depends(analyst)):
        content, frame = await csv_content(file)
        def work():
            try: chosen = json.loads(mapping)
            except ValueError as error: raise ValueError('Mapping must be a JSON object.') from error
            if not isinstance(chosen, dict) or not all(isinstance(v, str) for v in chosen.values()):
                raise ValueError('Mapping must associate canonical field names with CSV columns.')
            result = normalize(frame, chosen, adapter=adapter, timezone=declared_timezone,
                               timestamp_interpretation=timestamp_interpretation,
                               timestamp_unit=timestamp_unit, timestamp_origin=timestamp_origin)
            safe_filename = str(file.filename or 'uploaded.csv').replace('\\', '/').rsplit('/', 1)[-1]
            provenance = {'source_sha256': hashlib.sha256(content).hexdigest(), 'filename': safe_filename, 'mapping': chosen,
                'adapter': adapter, 'timestamp_interpretation': timestamp_interpretation,
                'timestamp_unit': timestamp_unit, 'timestamp_origin': timestamp_origin,
                'declared_timezone': declared_timezone, 'ignored_columns': result.ignored_columns,
                'warnings': result.warnings, 'model': None}
            if not result.frame.empty and 'timestamp' in result.frame:
                minimum, maximum = result.frame.timestamp.min(), result.frame.timestamp.max()
                if timestamp_interpretation == 'relative':
                    provenance.update(timestamp_min=float(minimum), timestamp_max=float(maximum))
                else:
                    provenance.update(timestamp_min=minimum.isoformat(), timestamp_max=maximum.isoformat())
            if model:
                if model != 'sgd':
                    raise HTTPException(503, detail='Neural execution remains blocked; this endpoint does not probe PyTorch.')
                # Only original model-compatible source columns feed the trusted saved model.
                id_source = chosen['transaction_id']
                model_frame = pd.read_csv(io.BytesIO(content), nrows=max_rows + 1)
                model_frame[id_source] = frame[id_source]
                scored, threshold = inference.score(model, model_frame)
                if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                    raise ValueError('Saved model returned an invalid threshold.')
                ids = scored[id_source].astype(str)
                expected = result.frame.transaction_id.astype(str)
                if ids.duplicated().any() or len(ids) != len(expected) or set(ids) != set(expected):
                    raise ValueError('Saved-model scores do not align with transaction IDs.')
                aligned = scored.assign(_canonical_id=ids).set_index('_canonical_id').loc[expected]
                scores = aligned.fraud_score.to_numpy(dtype=float)
                if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                    raise ValueError('Model returned invalid scores.')
                result.frame['fraud_score'] = scores
                result.frame['alert'] = scores >= threshold
                if hasattr(inference, 'explain_sgd'):
                    result.frame['risk_explanation'] = inference.explain_sgd(model_frame)
                artifact_path = root / 'artifacts/baseline/baseline_model.joblib'
                provenance.update(model='sgd', threshold=threshold, scored_at=datetime.now(timezone.utc).isoformat(),
                    model_sha256=sha256_file(artifact_path) if artifact_path.is_file() else None)
            identifier = store.ingest(result.frame, provenance, actor)
            return {'dataset_id': identifier, 'rows': len(result.frame), 'warnings': result.warnings,
                    'model': provenance['model'], 'note': 'Canonical data is not automatically compatible with IEEE-trained models.'}
        return safe(work)

    @router.get('/datasets')
    def datasets(include_archived: bool = Query(False)):
        return {'datasets': store.datasets(include_archived=include_archived)}

    @router.post('/datasets/{identifier}/archive')
    def archive_dataset(identifier: str, actor: str = Depends(analyst)):
        return safe(lambda: {'archived': store.archive_dataset(identifier, actor), 'dataset_id': identifier,
                             'note': 'Registration archived only; transactions, source files, cases and audit events are retained.'})

    @router.post('/datasets/{identifier}/restore')
    def restore_dataset(identifier: str, actor: str = Depends(analyst)):
        return safe(lambda: {'restored': store.restore_dataset(identifier, actor), 'dataset_id': identifier})

    @router.get('/datasets/{identifier}/transactions')
    def transactions(identifier: str, query: str = Query('', max_length=256),
                     limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                     min_risk: float | None = Query(None, ge=0, le=1)):
        def work():
            rows = store.transactions(identifier, query=query, limit=10000)
            if min_risk is not None: rows = [r for r in rows if r.get('fraud_score') is not None and r['fraud_score'] >= min_risk]
            return {'rows': rows[offset:offset + limit], 'total': len(rows)}
        return safe(work)

    @router.get('/datasets/{identifier}/transactions/{transaction_id}')
    def detail(identifier: str, transaction_id: str):
        def work():
            rows = store.transactions(identifier, limit=10000)
            row = next((r for r in rows if r['transaction_id'] == transaction_id), None)
            if row is None: raise KeyError('Transaction not found.')
            prior = [r for r in rows if r.get('timestamp') and row.get('timestamp') and r['timestamp'] < row['timestamp']]
            same = [r for r in prior if row.get('sender_id') is not None and r.get('sender_id') == row['sender_id']]
            comparable = [r['amount'] for r in same if r.get('amount') is not None and r.get('currency') == row.get('currency')]
            reasons = []
            if row.get('fraud_score') is not None and float(row['fraud_score']) >= .5: reasons.append('supervised fraud probability exceeds fixed review threshold')
            if row.get('anomaly_score') is not None: reasons.append('independent anomaly score is present; it is not a fraud probability')
            if row.get('drift_flag') is True: reasons.append('data-drift warning is present; it is not confirmed concept drift')
            if row.get('novelty_flag') is True: reasons.append('entity novelty indicator is present; identity is unverified')
            return {'transaction': row, 'context': {'strictly_earlier_same_sender_rows': len(same),
                'prior_same_currency_amount_median': float(np.median(comparable)) if comparable else None},
                'explanation_type': 'Observed historical context; not a model feature attribution or verified fraud evidence.',
                'risk_source': 'Saved SGD model' if row.get('fraud_score') is not None else 'No supervised model score',
                'flag_reasons': reasons}
        return safe(work)

    @router.get('/datasets/{identifier}/transactions/{transaction_id}/related')
    def related(identifier: str, transaction_id: str, limit: int = Query(100, ge=1, le=1000)):
        return safe(lambda: {'rows': store.related_transactions(identifier, transaction_id, limit=limit),
                             'relationship_fields': sorted(ENTITY_FIELDS),
                             'note': 'Observed source fields only; no card1 or inferred identity edges.'})

    @router.get('/datasets/{identifier}/entities')
    def entity(identifier: str, value: str = Query(..., min_length=1, max_length=256),
               field: str = Query('sender_id', pattern='^(sender_id|receiver_id|merchant_id|device_id|payment_method|location)$')):
        def work():
            rows = [r for r in store.transactions(identifier, limit=10000) if r.get(field) == value]
            amounts = [float(r['amount']) for r in rows if r.get('amount') is not None]
            return {'field': field, 'value': value, 'transaction_count': len(rows), 'rows': rows,
                    'connected_receivers': sorted({r['receiver_id'] for r in rows if r.get('receiver_id')}),
                    'connected_senders': sorted({r['sender_id'] for r in rows if r.get('sender_id')}),
                    'frequency': {'transactions_per_row': len(rows), 'amount_total': sum(amounts),
                                  'amount_mean': float(np.mean(amounts)) if amounts else None,
                                  'amount_max': max(amounts) if amounts else None},
                    'note': 'Observed values and relationships; ownership is unverified. card1 is not treated as identity.'}
        return safe(work)

    @router.post('/compare')
    def compare(body: Compare):
        def work():
            if body.reference_id == body.current_id:
                raise ValueError('Reference and current datasets must be different.')
            ref, cur = store.frame(body.reference_id), store.frame(body.current_id)
            metadata = {item['id']: item['provenance'] for item in store.datasets()}
            ref_meta, cur_meta = metadata.get(body.reference_id, {}), metadata.get(body.current_id, {})
            ref_mode = ref_meta.get('timestamp_interpretation', 'calendar')
            cur_mode = cur_meta.get('timestamp_interpretation', 'calendar')
            if ref_meta.get('adapter', 'generic') != cur_meta.get('adapter', 'generic'):
                raise ValueError('Reference and current datasets must use the same adapter and schema semantics.')
            if ref_mode != cur_mode:
                raise ValueError('Reference and current datasets must use the same timestamp interpretation.')
            timestamp_mode = ref_mode
            ref_unit, cur_unit = ref_meta.get('timestamp_unit'), cur_meta.get('timestamp_unit')
            if timestamp_mode == 'relative':
                if ref_unit != cur_unit:
                    raise ValueError('Relative reference and current datasets must use the same timestamp unit.')
                for frame in (ref, cur):
                    frame['timestamp'] = pd.to_numeric(frame.timestamp, errors='raise')
            else:
                for frame in (ref, cur): frame['timestamp'] = pd.to_datetime(frame.timestamp, utc=True)
            fields = ['amount'] + (['fraud_score'] if 'fraud_score' in ref and 'fraud_score' in cur else [])
            result = emerging_report(ref, cur, numeric_fields=fields, entity_field=body.entity_field,
                                     timestamp_mode=timestamp_mode, timestamp_unit=ref_unit)
            if body.anomaly:
                detector = (ReferenceAnomalyDetector() if body.anomaly_method == 'mad'
                            else IsolationForestAnomalyDetector())
                scores = detector.fit(ref).score(cur)
                result['anomaly'] = {'method': ('reference median/MAD deviation' if body.anomaly_method == 'mad'
                                                else 'Isolation Forest'), 'fit': 'reference amount only',
                    'scores': [{'transaction_id': str(i), 'anomaly_score': float(s)} for i, s in zip(cur.transaction_id, scores)],
                    'note': 'Raw anomaly scores are not fraud probabilities; no fraud threshold is selected; labels were not used.'}
            return result
        return safe(work)

    @router.get('/cases')
    def cases(include_archived: bool = Query(False)):
        return {'cases': store.cases(include_archived=include_archived)}

    @router.post('/cases')
    def create_case(body: CaseCreate, actor: str = Depends(analyst)):
        return safe(lambda: {'case_id': store.create_case(body.title, actor, body.priority,
                                                          dataset_id=body.dataset_id,
                                                          transaction_id=body.transaction_id,
                                                          note=body.note)})

    @router.get('/cases/{identifier}')
    def case(identifier: str): return safe(lambda: store.case(identifier))

    @router.post('/cases/{identifier}/archive')
    def archive_case(identifier: str, actor: str = Depends(analyst)):
        return safe(lambda: (store.act(identifier, actor, 'archive'),
                             {'archived': True, 'case_id': identifier})[1])

    @router.post('/cases/{identifier}/restore')
    def restore_case(identifier: str, actor: str = Depends(analyst)):
        return safe(lambda: (store.act(identifier, actor, 'restore'),
                             {'restored': True, 'case_id': identifier})[1])

    @router.post('/cases/{identifier}/actions')
    def action(identifier: str, body: CaseAction, actor: str = Depends(analyst)):
        safe(lambda: store.act(identifier, actor, **body.model_dump()))
        return {'recorded': True, 'feedback_used_for_training': False}

    @router.get('/audit')
    def audit(): return safe(store.verify_audit)

    @router.get('/datasets/{identifier}/export')
    def export(identifier: str):
        rows = safe(lambda: store.transactions(identifier, limit=10000))
        frame = pd.DataFrame(rows)
        # Spreadsheet formula injection protection for investigator exports.
        for col in frame.select_dtypes(include=['object', 'string']):
            frame[col] = frame[col].map(lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v)
        return Response(frame.to_csv(index=False), media_type='text/csv',
                        headers={'Content-Disposition': 'attachment; filename="fraudshift_transactions.csv"'})

    @router.get('/cases/{identifier}/export')
    def export_case(identifier: str):
        def work():
            detail = store.case(identifier)
            preview = []
            for assignment in detail['transactions']:
                rows = store.transactions(assignment['dataset_id'], query=assignment['transaction_id'], limit=10000)
                preview.extend(row for row in rows if str(row.get('transaction_id')) == assignment['transaction_id'])
            report = {'case': {k: detail[k] for k in ('id', 'title', 'status', 'priority', 'created', 'owner')},
                      'transactions': detail['transactions'], 'entities': detail['entities'],
                      'history': detail['history'], 'transaction_preview': preview}
            return Response(json.dumps(report, default=str, indent=2), media_type='application/json',
                            headers={'Content-Disposition': 'attachment; filename="fraudshift_case_report.json"'})
        return safe(work)

    @router.get('/monitoring')
    def monitoring(request: Request):
        return {'requests': dict(request.app.state.request_metrics), 'training_enabled': False,
                'neural_runtime': 'blocked; not probed', 'persistence': 'local SQLite; canonical mapped fields only'}

    app.include_router(router)
