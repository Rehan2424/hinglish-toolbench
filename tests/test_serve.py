import json
import random

import pytest

from htb import mock_backend
from htb.assistant import Assistant
from htb.gen.sampler import SAMPLERS, sample_context
from htb.tools import TOOLS


class Canned:
    """Backend that returns a fixed reply and records the prompt it was sent."""

    def __init__(self, reply):
        self.reply = reply
        self.prompt = None

    def chat(self, messages, **kw):
        self.prompt = messages
        return self.reply


CALL = json.dumps({"action": "call", "tool_calls": [
    {"name": "transfer_money", "arguments": {"recipient": "Priya", "amount": 1500, "mode": "upi"}},
    {"name": "transfer_money", "arguments": {"recipient": "Amit", "amount": "lots"}},
]})


def test_assistant_validates_calls_and_builds_the_prompt():
    backend = Canned("<think>hmm</think>" + CALL)
    r = Assistant(backend).run([{"role": "user", "content": "Priya ko 1500 bhejo"}],
                               city="Pune", now="2026-11-26T10:00")
    assert r.action == "call" and not r.ok
    good, bad = r.tool_calls
    assert good == {"name": "transfer_money", "valid": True,
                    "arguments": {"recipient": "Priya", "amount": 1500.0}}  # default dropped
    assert bad["valid"] is False and len(r.errors) == 1
    system = backend.prompt[0]["content"]
    assert "2026-11-26T10:00 (Thursday)" in system and "User's city: Pune" in system


def test_plain_text_assistant_turns_are_shown_to_the_model_as_json():
    backend = Canned(CALL)
    Assistant(backend).run([
        {"role": "user", "content": "Priya ko paise bhejo"},
        {"role": "assistant", "content": "Kitne paise?"},
        {"role": "user", "content": "1500"},
    ], now="2026-11-26T10:00")
    turn = backend.prompt[2]["content"]
    assert json.loads(turn) == {"action": "clarify", "message": "Kitne paise?"}
    already_json = json.dumps({"action": "clarify", "message": "Kitne?"})
    Assistant(backend).run([{"role": "user", "content": "a"},
                            {"role": "assistant", "content": already_json},
                            {"role": "user", "content": "b"}], now="2026-11-26T10:00")
    assert backend.prompt[2]["content"] == already_json


def test_assistant_reports_unparseable_output():
    r = Assistant(Canned("sorry, no idea")).run([{"role": "user", "content": "x"}])
    assert r.action == "error" and not r.ok


def test_mock_backend_covers_every_tool_deterministically():
    rng = random.Random(0)
    for name, sampler in SAMPLERS.items():
        for _ in range(20):
            args = sampler(rng, sample_context(rng)).args
            a, b = mock_backend.execute(name, args), mock_backend.execute(name, args)
            assert a == b and a["summary"]
    assert set(SAMPLERS) == set(TOOLS)


def test_http_api():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from htb.server import create_app

    client = TestClient(create_app(Canned(CALL), model_name="fake"))
    assert client.get("/health").json()["model"] == "fake"
    assert len(client.get("/api/tools").json()) == len(TOOLS)
    assert "Hinglish ToolBench" in client.get("/").text

    r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "x"}],
                                       "now": "2026-11-26T10:00"}).json()
    assert r["action"] == "call" and len(r["executions"]) == 1  # the invalid call is not run
    assert "Priya" in r["executions"][0]["summary"]

    bad = client.post("/api/chat", json={"messages": [{"role": "assistant", "content": "x"}]})
    assert bad.status_code == 422

    stats = client.get("/api/stats").json()
    assert stats["requests"] == 1 and stats["actions"] == {"call": 1}
    assert stats["invalid_responses"] == 1  # one of the two calls failed validation
    prom = client.get("/metrics").text
    assert 'htb_requests_total{action="call"} 1' in prom
    assert 'htb_tool_calls_total{tool="transfer_money",valid="false"} 1' in prom
    assert "htb_request_latency_seconds_count 1" in prom


def test_metrics_never_store_message_text():
    from htb.monitoring import Metrics

    m = Metrics("fake")
    m.record({"action": "clarify", "message": "secret text", "latency_ms": 1200, "ok": True})
    m.record_backend_error()
    assert "secret" not in m.prometheus() and "secret" not in json.dumps(m.stats())
    assert 'htb_request_latency_seconds_bucket{le="1"} 0' in m.prometheus()
    assert 'htb_request_latency_seconds_bucket{le="2"} 1' in m.prometheus()
    assert m.stats()["backend_errors"] == 1 and m.stats()["latency_s"]["p50"] == 1.2


def test_mcp_server_registers_tools():
    pytest.importorskip("mcp")
    import asyncio

    from htb.mcp_server import build_server

    server = build_server(Canned(CALL))
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"understand_request", "run_mock_tool"}


def test_web_api_matches_the_server_path():
    from htb import web_api

    msgs = json.loads(web_api.prompt(json.dumps([{"role": "user", "content": "x"}]), "Pune",
                                     "2026-11-26T10:00"))
    assert msgs[0]["role"] == "system" and "User's city: Pune" in msgs[0]["content"]
    out = json.loads(web_api.answer(CALL, 12.5))
    assert out["action"] == "call" and out["latency_ms"] == 12.5
    assert [c["valid"] for c in out["tool_calls"]] == [True, False]
    assert len(out["executions"]) == 1 and "Priya" in out["executions"][0]["summary"]
    assert json.loads(web_api.answer("no json here"))["action"] == "error"
    assert "Delhi" in json.loads(web_api.meta())["cities"]
