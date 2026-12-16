"""Opt-in bearer identities and bounded per-process rate controls for local research."""
from collections import deque
import hmac
import json
import logging
import os
import time
from uuid import uuid4

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

logger = logging.getLogger('fraudshift.access')


def install_access_controls(app, *, credentials=None, requests_per_minute=120):
    """Anonymous loopback is read-only for persistence. No credential is generated/stored."""
    if credentials is None:
        try: credentials = json.loads(os.getenv('FRAUDSHIFT_API_TOKENS', '{}'))
        except ValueError as error: raise ValueError('FRAUDSHIFT_API_TOKENS must be a JSON object.') from error
    if not isinstance(credentials, dict): raise ValueError('Token configuration must be an object.')
    for token, identity in credentials.items():
        if len(token) < 24 or not isinstance(identity, dict) or identity.get('role') not in {'viewer', 'analyst', 'admin'}:
            raise ValueError('Tokens need at least 24 characters and a viewer/analyst/admin role.')
        if not isinstance(identity.get('actor'), str) or not 1 <= len(identity['actor']) <= 100:
            raise ValueError('Token identity needs an actor of 1..100 characters.')
    if not 1 <= requests_per_minute <= 10000: raise ValueError('Invalid request rate limit.')
    windows = {}
    app.state.request_metrics = {'requests': 0, 'errors': 0, 'rate_limited': 0}

    @app.middleware('http')
    async def guard(request: Request, call_next):
        request_id = uuid4().hex
        app.state.request_metrics['requests'] += 1
        def early_response(detail, status_code, headers=None):
            app.state.request_metrics['errors'] += 1
            return JSONResponse({'detail': detail}, status_code=status_code,
                                headers={'X-Request-ID': request_id, 'Cache-Control': 'no-store',
                                         'X-Content-Type-Options': 'nosniff', **(headers or {})})
        host = request.client.host if request.client else ''
        identity = None
        supplied = request.headers.get('authorization', '')
        if supplied.startswith('Bearer '):
            for token, candidate in credentials.items():
                if hmac.compare_digest(supplied[7:].encode(), token.encode()): identity = candidate; break
        if request.method == 'OPTIONS': return await call_next(request)
        if request.url.path.startswith('/api/') and request.url.path not in {'/api/health', '/api/readiness'}:
            if identity is None and (credentials or supplied or host not in {'127.0.0.1', '::1', 'testclient'}):
                return early_response('Valid bearer authentication required.', 401)
        request.state.identity = identity or {'actor': 'local-viewer', 'role': 'viewer'}
        now = time.monotonic()
        for key in list(windows):
            if not windows[key] or windows[key][-1] < now - 60: del windows[key]
        key = (host, request.state.identity['actor'])
        if key not in windows and len(windows) >= 1024:
            app.state.request_metrics['rate_limited'] += 1
            return early_response('Request capacity reached.', 429)
        queue = windows.setdefault(key, deque())
        while queue and queue[0] <= now - 60: queue.popleft()
        if len(queue) >= requests_per_minute:
            app.state.request_metrics['rate_limited'] += 1
            return early_response('Rate limit exceeded.', 429, {'Retry-After': '60'})
        queue.append(now)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.error('unhandled_server_error', extra={'event': 'request_error', 'request_id': request_id})
            response = JSONResponse({'detail': 'Internal error. Consult server logs using the request ID.'}, status_code=500)
        if response.status_code >= 400: app.state.request_metrics['errors'] += 1
        # Exclude URL parameters, bodies, tokens and dataset/entity IDs from operational logs.
        route = request.scope.get('route')
        logger.info('request_complete', extra={'event': 'request_complete', 'request_id': request_id,
                    'method': request.method, 'route': getattr(route, 'path', 'unmatched'),
                    'status': response.status_code, 'elapsed_ms': round((time.perf_counter() - started) * 1000, 2)})
        response.headers['X-Request-ID'] = request_id
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response


def analyst(request: Request):
    identity = request.state.identity
    if identity['role'] not in {'analyst', 'admin'}:
        raise HTTPException(status_code=403, detail='An authenticated analyst role is required for persistent changes.')
    return identity['actor']
