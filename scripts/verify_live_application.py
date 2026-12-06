"""Loopback HTTP smoke checks of the existing app; no fitting or neural imports.

Uses actual saved SGD inference, synthetic CSVs and a unique investigation database.
Frontend HTTP delivery/CORS checks are not browser interaction or visual testing.
Run with the existing environment: python -B scripts/verify_live_application.py.
"""
from __future__ import annotations

import importlib.abc
import io
import json
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ImportError('Live verification forbids PyTorch imports; no DLL probe attempted.')


def main():
    sys.meta_path.insert(0, NoTorch())
    import httpx
    import pandas as pd
    import uvicorn
    from fraudshift.api import create_app, InferenceService
    from fraudshift.experiments.provenance import build_manifest, verify_manifest

    output = ROOT / 'reports/generated' / (
        'live_application_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + secrets.token_hex(3))
    output.mkdir(parents=True, exist_ok=False)
    protected = ['artifacts', 'data/raw', 'baselines', 'experiments/runs', 'configs',
                 'docs/IEEE_CIS_PLAN_MANIFEST.json', 'docs/IEEE_CIS_EXECUTION_PLAN.md',
                 '_phase1a_safety_20261109T073201Z/ieee_cis_execution_plan_v1',
                 '.vscode', 'demo_transactions.csv', 'requirements.txt', 'pyproject.toml',
                 'frontend/package.json', 'frontend/package-lock.json',
                 'data/processed/investigation.sqlite3']
    before = build_manifest(ROOT, protected, 'live-app-preservation')
    (output / 'before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
    token, viewer = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    service = InferenceService(ROOT)
    app = create_app(output / 'workspace', service=service, credentials={
        token: {'actor': 'synthetic-live-analyst', 'role': 'analyst'},
        viewer: {'actor': 'synthetic-live-viewer', 'role': 'viewer'}})
    sock = socket.socket()
    # Match the existing frontend default. If occupied, stop instead of replacing
    # or killing another service. The server is shut down after this check.
    sock.bind(('127.0.0.1', 8000))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port,
                                         access_log=False, log_level='warning'))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    checks = []

    def check(name, condition):
        checks.append({'name': name, 'passed': bool(condition)})
        if not condition:
            raise AssertionError(name)

    result = {'browser': 'Unavailable: no connected browser; UI interaction/layout not verified.',
              'input': 'synthetic only; actual saved SGD checkpoint; no training',
              'checks': checks, 'api_port': port}
    try:
        deadline = time.monotonic() + 20
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(.05)
        check('FastAPI loopback server starts', server.started)
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', headers={'Authorization': 'Bearer ' + token}, timeout=30) as client:
            def call(method, path, status=200, **kwargs):
                response = client.request(method, path, **kwargs)
                check(f'{method} {path.split("?")[0]} returns {status}', response.status_code == status)
                return response

            health = call('GET', '/api/health').json()
            result['health'] = health
            check('saved SGD loads', health['models']['sgd']['available'])
            check('health distinguishes loaded SGD from unverified neural metadata',
                  health['models']['sgd']['runtime_state'] == 'loaded' and
                  all(health['models'][k]['runtime_state'] == 'unverified' for k in ('mlp', 'graphsage')))
            metadata = call('GET', '/api/models').json()['models']
            result['model_metadata_summary'] = {k: {a: v for a, v in v.items() if a != 'required_columns'}
                                                for k, v in metadata.items()}
            reports = call('GET', '/api/reports').json()
            check('historical common and original reports returned separately',
                  'common_holdout' in reports and len(reports['original_evaluations']) == 3)
            with httpx.Client(timeout=15) as frontend:
                page = frontend.get('http://127.0.0.1:5173/')
                check('Vite serves React entry HTML', page.status_code == 200 and '/src/main.tsx' in page.text)
                module = frontend.get('http://127.0.0.1:5173/src/main.tsx')
                check('Vite transforms React entry module', module.status_code == 200 and 'createRoot' in module.text)
                api_module = frontend.get('http://127.0.0.1:5173/src/lib/api.ts')
                check('frontend delivered API module targets running backend default',
                      api_module.status_code == 200 and 'http://127.0.0.1:8000' in api_module.text and port == 8000)
            cors = call('OPTIONS', '/api/investigation/datasets', headers={
                'Origin': 'http://127.0.0.1:5173', 'Access-Control-Request-Method': 'POST',
                'Access-Control-Request-Headers': 'authorization,content-type'})
            check('frontend origin and bearer headers accepted by CORS',
                  cors.headers.get('access-control-allow-origin') == 'http://127.0.0.1:5173')
            frame = pd.DataFrame([{c: 0 for c in metadata['sgd']['required_columns']} for _ in range(2)])
            frame['TransactionID'] = [90000001, 90000002]
            content = frame.to_csv(index=False).encode()
            scores = call('POST', '/api/score', data={'model': 'sgd'},
                          files={'file': ('synthetic.csv', content, 'text/csv')}).json()
            check('saved SGD produces aligned finite probabilities', scores['row_count'] == 2 and
                  {r['TransactionID'] for r in scores['rows']} == {90000001, 90000002} and
                  all(0 <= r['fraud_score'] <= 1 for r in scores['rows']))
            call('POST', '/api/score', status=422, data={'model': 'unknown'}, files={'file': ('bad.csv', b'x\n1\n')})
            call('POST', '/api/score', status=422, data={'model': 'sgd'}, files={'file': ('bad.csv', b'x\n1\n')})
            denied = call('GET', '/api/investigation/datasets', status=401, headers={
                'Authorization': 'Bearer invalid', 'Origin': 'http://127.0.0.1:5173'})
            check('browser can read authentication error through CORS',
                  denied.headers.get('access-control-allow-origin') == 'http://127.0.0.1:5173')
            call('POST', '/api/investigation/cases', status=403, headers={'Authorization': 'Bearer ' + viewer}, json={'title': 'denied'})
            mapping = {k: k for k in ('transaction_id', 'timestamp', 'amount', 'currency', 'sender_id', 'receiver_id')}
            # Exercise the real saved checkpoint's explanation path, not a stub.
            model_input = frame.copy()
            model_input['timestamp'] = ['2025-03-01T00:00:00Z', '2025-03-01T01:00:00Z']
            model_mapping = {'transaction_id': 'TransactionID', 'timestamp': 'timestamp', 'amount': 'TransactionAmt'}
            scored_dataset = call('POST', '/api/investigation/datasets',
                data={'mapping': json.dumps(model_mapping), 'model': 'sgd'},
                files={'file': ('synthetic_model_input.csv', model_input.to_csv(index=False).encode())}).json()['dataset_id']
            scored_detail = call('GET', f'/api/investigation/datasets/{scored_dataset}/transactions/90000001').json()['transaction']
            import numpy as np
            explanation = scored_detail['risk_explanation']
            probability = float(np.exp(-np.logaddexp(0., -explanation['logit'])))
            check('actual saved SGD explanation reconstructs its transaction probability',
                  explanation['method'] == 'exact linear logit contributions' and
                  abs(probability - scored_detail['fraud_score']) < 1e-6)
            def synthetic(start, prefix, shifted=False):
                return pd.DataFrame({'transaction_id': [prefix + str(i) for i in range(40)],
                    'timestamp': pd.date_range(start, periods=40, freq='h', tz='UTC').astype(str),
                    'amount': [float(i + (1000 if shifted else 10)) for i in range(40)],
                    'currency': ['INR'] * 40, 'sender_id': ['new' if shifted else 'known'] * 40,
                    'receiver_id': ['receiver'] * 40}).to_csv(index=False).encode()
            old, new = synthetic('2025-01-01', 'old'), synthetic('2025-02-01', 'new', True)
            inspected = call('POST', '/api/investigation/inspect', files={'file': ('old.csv', old)}).json()
            check('column aliases detected', inspected['mapping']['transaction_id'] == 'transaction_id')
            def ingest(csv):
                return call('POST', '/api/investigation/datasets', data={'mapping': json.dumps(mapping)},
                            files={'file': ('synthetic.csv', csv)}).json()['dataset_id']
            reference, current = ingest(old), ingest(new)
            call('POST', '/api/investigation/datasets', status=422, data={'mapping': json.dumps(mapping)},
                 files={'file': ('bad.csv', new.replace(b'1000.0', b'not-an-amount'))})
            base = '/api/investigation/datasets/' + current
            rows = call('GET', base + '/transactions', params={'query': 'new0'}).json()
            check('search returns exact synthetic transaction', rows['total'] == 1 and rows['rows'][0]['transaction_id'] == 'new0')
            detail = call('GET', base + '/transactions/new1').json()
            check('context excludes same/future timestamps', detail['context']['strictly_earlier_same_sender_rows'] == 1)
            entity = call('GET', base + '/entities', params={'value': 'new'}).json()
            check('entity history and observed relationship', entity['transaction_count'] == 40 and entity['connected_receivers'] == ['receiver'])
            drift = call('POST', '/api/investigation/compare', json={
                'reference_id': reference, 'current_id': current, 'anomaly': True}).json()
            check('synthetic shift novelty and anomaly detected', drift['distribution']['amount']['shift_flag'] and
                  drift['novelty']['unseen_rows'] == 40 and len(drift['anomaly']['scores']) == 40 and
                  min(s['anomaly_score'] for s in drift['anomaly']['scores']) > 10)
            call('POST', '/api/investigation/compare', status=422, json={'reference_id': current, 'current_id': reference})
            identifier = call('POST', '/api/investigation/cases', json={'title': 'Synthetic live review'}).json()['case_id']
            case = '/api/investigation/cases/' + identifier
            for action in ({'action': 'assign', 'dataset_id': current, 'transaction_id': 'new0'},
                           {'action': 'note', 'text': 'Synthetic investigation only'},
                           {'action': 'status', 'text': 'investigating'},
                           {'action': 'feedback', 'text': 'confirmed_fraud', 'dataset_id': current, 'transaction_id': 'new0'}):
                call('POST', case + '/actions', json=action)
            history = call('GET', case).json()
            check('case feedback explicitly excluded from ground truth/training',
                  history['status'] == 'investigating' and history['history'][-1]['payload']['ground_truth'] is False and
                  history['history'][-1]['payload']['use_for_training'] is False)
            from fraudshift.investigation import InvestigationStore
            reopened = InvestigationStore(output / 'workspace/data/processed/investigation.sqlite3')
            check('case persists across independent connection', reopened.case(identifier)['status'] == 'investigating')
            check('audit chain verifies over HTTP', call('GET', '/api/investigation/audit').json()['verified'])
            check('transaction CSV export', 'transaction_id' in call('GET', base + '/export').text)
            monitoring = call('GET', '/api/investigation/monitoring')
            check('monitoring counters and security headers', monitoring.json()['requests']['errors'] >= 5 and
                  monitoring.headers.get('x-request-id') and monitoring.headers.get('cache-control') == 'no-store')
            call('GET', '/api/investigation/datasets/missing/transactions', status=404)
            check('PyTorch was never imported', 'torch' not in sys.modules)
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()
        check('owned API server stopped', not thread.is_alive())
        preservation = verify_manifest(ROOT, before)
        result['preservation'] = {'checked': len(preservation['ok']), 'changed': preservation['changed'], 'missing': preservation['missing']}
        result['passed'] = sum(c['passed'] for c in checks)
        result['failed'] = sum(not c['passed'] for c in checks)
        (output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({'report': str(output / 'result.json'), 'passed': result['passed'], 'failed': result['failed'],
                          'error': result.get('error'), 'preservation': result['preservation']}, indent=2))
    return int(bool(result.get('error') or result['failed'] or preservation['changed'] or preservation['missing']))


if __name__ == '__main__':
    raise SystemExit(main())
