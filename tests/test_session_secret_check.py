"""The proxy refuses to start on the session secret it ships with.

Nagatha's review of story 887, finding M11: the admin session cookie is signed
with `SESSION_SECRET`, whose shipped value is public, so a proxy left on it
lets anyone write themselves an administrator's session.
"""
import pytest
from fastapi.testclient import TestClient

import app.main as main


def _start():
    with TestClient(main.create_app()):
        pass


@pytest.mark.parametrize("value", [main.DEFAULT_SESSION_SECRET, "", "  ", "short"])
def test_the_proxy_refuses_to_start_on_the_shipped_or_an_empty_session_secret(
        monkeypatch, value):
    monkeypatch.setattr(main.config, "session_secret", value)
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        _start()


def test_the_proxy_starts_on_a_secret_of_its_own(monkeypatch, db_maker):
    async def _no_probe():
        return None

    monkeypatch.setattr(main, "connectivity_probe_loop", _no_probe)
    monkeypatch.setattr(main.config, "session_secret", "a-long-random-value-of-its-own")
    _start()
