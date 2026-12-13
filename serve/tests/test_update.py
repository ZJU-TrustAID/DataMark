import importlib
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from serve import server as srv


@pytest.fixture(params=['chapter', 'standalone'])
def service(request):
    module = srv if request.param == 'chapter' else importlib.import_module('toolkit_server')
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), module.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield module, f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=2)


def request(base, path, payload=None, headers=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=body, headers=headers or {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def test_update_page_and_version(service):
    _, base = service
    status, body = request(base, '/api/health')
    assert status == 200
    versions = json.loads((Path(__file__).resolve().parents[2] / 'versions.json').read_text(encoding='utf-8'))
    assert json.loads(body)['version'] == versions['datamark']
    status, body = request(base, '/')
    assert status == 200 and 'static/update.js' in body
    assert request(base, '/static/update.js')[0] == 200
    assert request(base, '/static/update.css')[0] == 200


def test_update_checks_request_and_reports_result(service, monkeypatch):
    module, base = service
    payload = {'install_id': 'test-install-1234'}
    assert request(base, '/api/update', payload)[0] == 403
    assert request(base, '/api/update', payload, {
        'X-TrustLLM-Update': '1', 'Origin': 'https://example.com',
    })[0] == 403
    monkeypatch.setattr(module, 'run_update', lambda install_id: {
        'ok': False, 'error': 'WORKTREE_DIRTY', 'message': 'dirty',
    })
    assert request(base, '/api/update', payload, {'X-TrustLLM-Update': '1'})[0] == 409
    monkeypatch.setattr(module, 'run_update', lambda install_id: {
        'ok': True, 'updated': True, 'versions': {'datamark': '1.0.1'},
    })
    restarted = []
    monkeypatch.setattr(module, 'schedule_restart', lambda: restarted.append(True))
    status, body = request(base, '/api/update', payload, {'X-TrustLLM-Update': '1'})
    assert status == 200 and json.loads(body)['restart_required']
    assert restarted == [True]


def test_chapter_update_rejects_running_job(service, monkeypatch):
    module, base = service
    if module is srv:
        monkeypatch.setattr(module, 'has_running_job', lambda: True)
    else:
        status = module.model_status()
        monkeypatch.setattr(module, 'model_status', lambda: {**status, 'job_running': True})
    status, _ = request(base, '/api/update', {}, {'X-TrustLLM-Update': '1'})
    assert status == 409
