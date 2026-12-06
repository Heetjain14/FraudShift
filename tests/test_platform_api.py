import json

from fastapi.testclient import TestClient
import pytest

from fraudshift.api import create_app

TOKEN = 'test-analyst-credential-0123456789'
VIEWER = 'test-viewer-credential-0123456789'
CSV = b'transaction_id,timestamp,amount,currency,sender_id,receiver_id,private\n001,2025-01-01T00:00:00Z,10,INR,a,b,secret\n002,2025-01-02T00:00:00Z,99,INR,a,c,secret\n'
MAPPING = {k: k for k in ['transaction_id', 'timestamp', 'amount', 'currency', 'sender_id', 'receiver_id']}


class Stub:
    def health(self): return {'status': 'ok', 'models': {}}


def client(tmp_path, **kwargs):
    return TestClient(create_app(tmp_path, service=Stub(), credentials={
        TOKEN: {'actor': 'alice', 'role': 'analyst'}, VIEWER: {'actor': 'bob', 'role': 'viewer'}}, **kwargs))


def auth(token=TOKEN): return {'Authorization': 'Bearer ' + token}


def upload(c, content=CSV, **options):
    return c.post('/api/investigation/datasets', headers=auth(),
        data={'mapping': json.dumps(MAPPING), **options}, files={'file': ('data.csv', content, 'text/csv')})


def test_upload_search_detail_entity_case_feedback_export_and_restart(tmp_path):
    c = client(tmp_path)
    inspect = c.post('/api/investigation/inspect', headers=auth(), files={'file': ('data.csv', CSV, 'text/csv')})
    assert inspect.status_code == 200 and inspect.json()['mapping']['transaction_id'] == 'transaction_id'
    response = upload(c)
    assert response.status_code == 200, response.text
    data = response.json()['dataset_id']
    base = '/api/investigation/datasets/' + data
    rows = c.get(base + '/transactions', params={'query': '001'}, headers=auth()).json()
    assert rows['total'] == 1 and 'private' not in rows['rows'][0]
    assert c.get(base + '/transactions/002', headers=auth()).json()['context']['strictly_earlier_same_sender_rows'] == 1
    entity = c.get(base + '/entities', params={'value': 'a'}, headers=auth()).json()
    assert entity['connected_receivers'] == ['b', 'c']
    case = c.post('/api/investigation/cases', headers=auth(), json={'title': 'Review'}).json()['case_id']
    route = '/api/investigation/cases/' + case
    for action in [{'action': 'assign', 'dataset_id': data, 'transaction_id': '001'},
                   {'action': 'note', 'text': 'Needs confirmation'},
                   {'action': 'feedback', 'text': 'confirmed_fraud', 'dataset_id': data, 'transaction_id': '001'}]:
        assert c.post(route + '/actions', headers=auth(), json=action).status_code == 200
    history = client(tmp_path).get(route, headers=auth()).json()['history']
    assert history[-1]['payload']['ground_truth'] is False
    assert c.get('/api/investigation/audit', headers=auth()).json()['verified']
    assert 'transaction_id' in c.get(base + '/export', headers=auth()).text
    assert c.get(base + '/transactions', params={'min_risk': '.5'}, headers=auth()).json()['total'] == 0


def test_auth_roles_validation_rate_limit_and_neural_guard(tmp_path):
    c = client(tmp_path)
    assert c.get('/api/investigation/cases').status_code == 401
    assert c.get('/api/investigation/cases', headers=auth(VIEWER)).status_code == 200
    assert c.post('/api/investigation/cases', headers=auth(VIEWER), json={'title': 'No'}).status_code == 403
    assert c.post('/api/investigation/cases', headers=auth(), json={'title': '', 'actor': 'spoof'}).status_code == 422
    assert upload(c, model='mlp').status_code == 503
    assert c.get('/api/investigation/datasets', headers=auth()).json()['datasets'] == []
    limited = client(tmp_path, requests_per_minute=1)
    assert limited.get('/api/investigation/schema', headers=auth()).status_code == 200
    assert limited.get('/api/investigation/schema', headers=auth()).status_code == 429


def test_anonymous_loopback_persistence_is_denied_and_errors_are_bounded(tmp_path):
    c = TestClient(create_app(tmp_path, service=Stub(), credentials={}))
    assert c.post('/api/investigation/cases', json={'title': 'No'}).status_code == 403
    c = client(tmp_path)
    assert upload(c, mapping='[]').status_code == 422
    assert c.get('/api/investigation/datasets/missing/transactions', headers=auth()).status_code == 404
    assert c.get('/api/investigation/datasets/missing/transactions', params={'limit': -1}, headers=auth()).status_code == 422


def test_compare_chronological_windows_and_anomaly_baseline(tmp_path):
    c = client(tmp_path)
    old = upload(c).json()['dataset_id']
    content = CSV.replace(b'2025-01-01', b'2025-02-01').replace(b'2025-01-02', b'2025-02-02')
    content = content.replace(b'001,', b'101,').replace(b'002,', b'102,')
    new = upload(c, content).json()['dataset_id']
    r = c.post('/api/investigation/compare', headers=auth(), json={'reference_id': old, 'current_id': new})
    assert r.status_code == 200, r.text
    assert r.json()['distribution']['amount']['psi'] == 0
    reversed_r = c.post('/api/investigation/compare', headers=auth(), json={'reference_id': new, 'current_id': old})
    assert reversed_r.status_code == 422


def test_saved_score_alignment_numeric_types_provenance_and_explanations(tmp_path):
    class Scorer(Stub):
        def score(self, model, frame):
            assert frame.amount.dtype.kind in 'if'
            scored = frame.copy(); scored['fraud_score'] = [.1, .9]; scored['alert'] = [False, True]
            return scored.iloc[::-1], .5
        def explain_sgd(self, frame):
            return [{'method': 'test fixture', 'amount': float(v)} for v in frame.amount]
    c = TestClient(create_app(tmp_path, service=Scorer(), credentials={TOKEN: {'actor': 'alice', 'role': 'analyst'}}))
    response = upload(c, model='sgd')
    assert response.status_code == 200, response.text
    dataset = response.json()['dataset_id']
    rows = c.get(f'/api/investigation/datasets/{dataset}/transactions', headers=auth()).json()['rows']
    assert rows[0]['transaction_id'] == '001' and rows[0]['fraud_score'] == .1
    assert rows[1]['fraud_score'] == .9 and rows[1]['risk_explanation']['amount'] == 99
    assert c.get(f'/api/investigation/datasets/{dataset}/transactions', headers=auth(), params={'min_risk': .8}).json()['total'] == 1
    provenance = c.get('/api/investigation/datasets', headers=auth()).json()['datasets'][0]['provenance']
    assert provenance['model'] == 'sgd' and provenance['source_sha256'] and provenance['scored_at']


def test_missing_model_is_503_and_does_not_publish_dataset(tmp_path):
    class Unavailable(Stub):
        def score(self, model, frame): raise RuntimeError('Saved model unavailable.')
    c = TestClient(create_app(tmp_path, service=Unavailable(), credentials={TOKEN: {'actor': 'a', 'role': 'analyst'}}))
    assert upload(c, model='sgd').status_code == 503
    assert c.get('/api/investigation/datasets', headers=auth()).json()['datasets'] == []


def test_export_neutralizes_spreadsheet_formulas(tmp_path):
    c = client(tmp_path)
    response = upload(c, CSV.replace(b'001,', b'=cmd,').replace(b',a,b,', b',@sender,b,'))
    assert response.status_code == 200
    data = response.json()['dataset_id']
    exported = c.get(f'/api/investigation/datasets/{data}/export', headers=auth()).text
    assert "'=cmd" in exported and "'@sender" in exported


def test_invalid_token_configuration_fails_closed(tmp_path):
    with pytest.raises(ValueError): create_app(tmp_path, service=Stub(), credentials={'short': {'actor': 'x', 'role': 'analyst'}})
    with pytest.raises(ValueError): create_app(tmp_path, service=Stub(), credentials={TOKEN: {'actor': 'x', 'role': 'superuser'}})


@pytest.mark.parametrize('failure', ['authentication', 'authorization', 'rate_limit'])
def test_browser_can_read_access_control_errors(tmp_path, failure):
    origin = 'http://127.0.0.1:5173'
    c = client(tmp_path, requests_per_minute=1 if failure == 'rate_limit' else 120)
    headers = {'Origin': origin, **auth('invalid' if failure == 'authentication' else VIEWER)}
    if failure == 'rate_limit':
        assert c.get('/api/investigation/schema', headers=headers).status_code == 200
    response = (c.post('/api/investigation/cases', json={'title': 'denied'}, headers=headers)
                if failure == 'authorization' else c.get('/api/investigation/schema', headers=headers))
    assert response.status_code == {'authentication': 401, 'authorization': 403, 'rate_limit': 429}[failure]
    assert response.headers.get('access-control-allow-origin') == origin
    assert response.headers.get('x-request-id')
    assert response.json()['detail']


def test_disallowed_origin_does_not_get_cors_access(tmp_path):
    response = client(tmp_path).get('/api/investigation/schema', headers={
        'Origin': 'https://untrusted.invalid', **auth('invalid')})
    assert response.status_code == 401
    assert 'access-control-allow-origin' not in response.headers
