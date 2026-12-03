import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.verify_live_model import run

TOKEN = "secret-token"


@pytest.fixture
def fake_app():
    state = {"version": "4", "not_ready_polls": 0, "ready_polls": 0, "reloads": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, payload=None):
            body = json.dumps(payload).encode("utf-8") if payload is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/ready":
                state["ready_polls"] += 1
                if state["ready_polls"] <= state["not_ready_polls"]:
                    self._send(503, {"detail": "Model is not ready."})
                else:
                    self._send(200, {"status": "ready"})
            elif self.path == "/model-info":
                self._send(200, {"model_version": state["version"], "status": "ready"})
            else:
                self._send(404)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/admin/reload":
                if self.headers.get("X-Admin-Token") != TOKEN:
                    self._send(401, {"detail": "Invalid admin token."})
                else:
                    state["reloads"] += 1
                    self._send(200, {"status": "reloaded"})
            elif self.path == "/predict":
                self._send(
                    200,
                    {
                        "product": "Credit card or prepaid card",
                        "product_confidence": 0.9,
                        "issue_group": "Fees or interest",
                        "issue_group_confidence": 0.8,
                        "issue_top3": ["a", "b", "c"],
                    },
                )
            else:
                self._send(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", state
    server.shutdown()
    server.server_close()


def verify(url, expected, token=TOKEN, **kwargs):
    return run(url, expected, token, ready_timeout=5, poll_interval=0.05, request_timeout=5, **kwargs)


def test_passes_when_the_expected_version_is_served(fake_app):
    url, state = fake_app
    assert verify(url, "4") == 0
    assert state["reloads"] == 1


def test_fails_when_a_different_version_is_served(fake_app):
    url, _ = fake_app
    assert verify(url, "5") == 1


def test_fails_when_the_reload_is_rejected(fake_app):
    url, state = fake_app
    assert verify(url, "4", token="wrong-token") == 1
    assert state["reloads"] == 0


def test_waits_until_the_app_is_ready(fake_app):
    url, state = fake_app
    state["not_ready_polls"] = 2
    assert verify(url, "4") == 0
    assert state["ready_polls"] == 3


def test_skips_when_url_or_token_is_missing():
    assert run("", "4", TOKEN) == 0
    assert run("http://127.0.0.1:9", "4", "") == 0


def test_skip_reload_does_not_need_a_token(fake_app):
    url, state = fake_app
    assert verify(url, "4", token="", skip_reload=True) == 0
    assert state["reloads"] == 0