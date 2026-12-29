"""Memory work reaches the local model server marked to go first (hive feature 1119).

The hive marks memory work with a request `priority` that vLLM's priority
scheduling serves ahead of every other waiting request. The proxy passes it to
a model server on this machine and takes it off for a hosted provider, which
does not schedule by it and may refuse a field it does not know.
"""
from app.proxy.chat_completions import native_passthrough_body

BODY = {"model": "asked-name", "messages": [{"role": "user", "content": "save this"}],
        "priority": -10}


import pytest


@pytest.mark.parametrize("host", ["127.0.0.1:11437", "localhost:11434", "[::1]:11437",
                                  "host.docker.internal:11437"])
def test_memory_works_priority_reaches_the_local_model_server(host):
    sent = native_passthrough_body(BODY, model="qwen4-35b-q8-131k", stream=False,
                                   upstream_url=f"http://{host}/v1/chat/completions")

    assert sent["priority"] == BODY["priority"]
    assert sent["model"] == "qwen4-35b-q8-131k"


def test_a_hosted_provider_is_not_sent_the_priority():
    sent = native_passthrough_body(BODY, model="gpt-x", stream=False,
                                   upstream_url="https://api.openai.com/v1/chat/completions")

    assert "priority" not in sent
    assert sent["messages"] == BODY["messages"]
