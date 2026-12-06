"""JSON-in, JSON-out entry points for the in-browser demo.

The demo page (``web/``) runs this package in Pyodide, next to the model running in
llama.cpp compiled to WebAssembly (wllama). The page only moves strings: the prompt, the
validation and the mock tool results come from the same code as the benchmark and the
HTTP service.
"""

from __future__ import annotations

import json

from . import mock_backend
from .assistant import build_prompt, read_reply
from .lexicon import CITIES


def meta() -> str:
    return json.dumps({"cities": sorted(CITIES)})


def prompt(messages_json: str, city: str, now: str) -> str:
    """Chat messages for the model, as JSON."""
    return json.dumps(build_prompt(json.loads(messages_json), city=city, now=now),
                      ensure_ascii=False)


def answer(raw: str, latency_ms: float = 0.0, execute: bool = True) -> str:
    """Validated result of the model's reply, with mock results for the valid calls."""
    result = read_reply(raw, latency_ms)
    executions = []
    if execute and result.action == "call":
        executions = [mock_backend.execute(c["name"], c["arguments"])
                      for c in result.tool_calls if c["valid"]]
    return json.dumps({**result.to_dict(), "executions": executions}, ensure_ascii=False)
