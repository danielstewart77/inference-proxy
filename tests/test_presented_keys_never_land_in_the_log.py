"""The key a caller presents is never written to the proxy's log.

Review 887, J1. A mind opens `/v1/responses` carrying its hive key before the
proxy knows that key, or connects to an unknown socket path carrying it on
every request; both used to land the raw value in `proxy.log`, and the same
key also opens the gateway, the memory store and the tools. The refusal line
still says which slot was empty — that is the whole of what it is for — and
carries no value. Driven through the real application: the socket routes
answer, and what this reads is what the log produced.

The collector is a handler on the `proxy` logger itself rather than pytest's
`caplog`: the migration tests run alembic, and alembic's `fileConfig`
reconfigures the logging manager and drops capture handlers from the root.
The app's own logger is the thing under test, so the fixture puts it back
into the state `app.utils` gives it — enabled, at the level the app set —
and listens on it directly.
"""
from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.main import create_app  # noqa: E402 - conftest arms the config first

FAKE_KEY = "hmp-a-fake-key-that-opens-nothing"  # secret-guard: allow


class _Collector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@pytest.fixture
def proxy_log():
    logger = logging.getLogger("proxy")
    was_disabled = logger.disabled
    logger.disabled = False
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    collector = _Collector()
    logger.addHandler(collector)
    try:
        yield collector
    finally:
        logger.removeHandler(collector)
        logger.disabled = was_disabled


@pytest.fixture
def client(db_maker, monkeypatch):
    import app.proxy.websocket as ws

    monkeypatch.setattr(ws, "SessionLocal", db_maker)
    with TestClient(create_app()) as c:
        yield c


def test_a_websocket_refused_for_its_key_logs_that_no_value_was_written(client, proxy_log):
    with client.websocket_connect(
            "/v1/responses",
            headers={"Authorization": f"Bearer {FAKE_KEY}"}) as sock:
        assert json.loads(sock.receive_text()) == {"error": "Invalid API key"}

    refused = [line for line in proxy_log.lines if "Auth failed" in line]
    assert refused, f"the refusal was not logged at all: {proxy_log.lines}"
    assert all(FAKE_KEY not in line for line in proxy_log.lines), \
        f"the presented key landed in the log: {refused}"
    # The line still tells an operator the key was presented and not empty.
    assert "<present" in refused[0]


def test_an_unknown_socket_path_does_not_log_the_key_it_receives(client, proxy_log):
    with client.websocket_connect(
            "/v1/nowhere",
            headers={"Authorization": f"Bearer {FAKE_KEY}"}) as sock:
        assert "Unknown WebSocket endpoint" in json.loads(sock.receive_text())["error"]

    caught = [line for line in proxy_log.lines if "WS Catch-All" in line]
    assert caught, f"the catch-all was not logged at all: {proxy_log.lines}"
    assert all(FAKE_KEY not in line for line in proxy_log.lines), \
        f"the presented key landed in the log: {caught}"
    assert "<present" in caught[0]