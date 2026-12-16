"""Small dependency-free structured logging and readiness helpers."""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {'timestamp': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
                   'level': record.levelname, 'logger': record.name,
                   'event': getattr(record, 'event', record.getMessage()),
                   'message': record.getMessage()}
        for key in ('request_id', 'method', 'route', 'status', 'elapsed_ms', 'actor'):
            if hasattr(record, key): payload[key] = getattr(record, key)
        return json.dumps(payload, separators=(',', ':'), ensure_ascii=True)


def configure_logging():
    value = os.getenv('FRAUDSHIFT_LOG_LEVEL', 'INFO').upper()
    if value not in {'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'}:
        raise ValueError('FRAUDSHIFT_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL.')
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger('fraudshift')
    root.setLevel(value)
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False
    return {'level': value, 'format': 'json', 'destination': 'stderr'}
