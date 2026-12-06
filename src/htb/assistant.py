"""Run the assistant on a live conversation and return validated tool calls.

This is the piece a product would embed. It builds the same prompt the benchmark
uses, sends it to any chat backend (a local llama.cpp server for the small model, or
a hosted API), parses the reply, and validates every call against the tool schemas.
Invalid calls are reported, never silently executed.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

from .eval.parse import extract_json, parse_prediction
from .prompting import render_system
from .schema import Context
from .tools import ToolCallError, canonicalize

IST = timezone(timedelta(hours=5, minutes=30))


class ChatBackend(Protocol):
    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str: ...


@dataclass
class Result:
    action: str  # call | clarify | respond | error
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    message: str | None = None
    errors: list[str] = field(default_factory=list)
    raw: str = ""
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.action != "error" and not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def now_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%dT%H:%M")


def _as_model_turn(message: dict[str, str]) -> str:
    """Earlier assistant turns must look like the model's own output (one JSON object),
    as they do in the training data. A plain-text turn from a client is the follow-up
    question it showed the user, so it is wrapped as a clarify action."""
    content = message["content"]
    if message["role"] != "assistant":
        return content
    obj = extract_json(content)
    if isinstance(obj, dict) and "action" in obj:
        return content
    return json.dumps({"action": "clarify", "message": content}, ensure_ascii=False)


def build_prompt(messages: list[dict[str, str]], *, city: str = "Delhi",
                 now: str | None = None) -> list[dict[str, str]]:
    """Chat messages for the model: the benchmark's system prompt, then the conversation
    so far, which must end with the user's turn."""
    if not messages or messages[-1].get("role") != "user":
        raise ValueError("conversation must end with a user message")
    ctx = Context(now=now or now_ist(), city=city)
    prompt = [{"role": "system", "content": render_system(ctx)}]
    prompt += [{"role": m["role"], "content": _as_model_turn(m)} for m in messages]
    return prompt


def read_reply(raw: str, latency_ms: float = 0.0) -> Result:
    """Parse the model's reply and validate every proposed call against its schema."""
    pred = parse_prediction(raw)
    if pred is None:
        return Result("error", errors=["model output is not a valid response object"],
                      raw=raw, latency_ms=latency_ms)
    calls, errors = [], []
    for call in pred.tool_calls:
        try:
            args = canonicalize(call["name"], call["arguments"])
            calls.append({"name": call["name"], "arguments": args, "valid": True})
        except ToolCallError as exc:
            errors.append(f"{call['name']}: {str(exc).splitlines()[0]}")
            calls.append({**call, "valid": False})
    return Result(pred.action, calls, pred.message, errors, raw, latency_ms)


class Assistant:
    """``build_prompt`` -> any chat backend -> ``read_reply``. The in-browser demo runs
    the same two functions in Pyodide around a model running in WebAssembly."""

    def __init__(self, backend: ChatBackend, *, max_tokens: int = 512) -> None:
        self.backend = backend
        self.max_tokens = max_tokens

    def run(self, messages: list[dict[str, str]], *, city: str = "Delhi",
            now: str | None = None) -> Result:
        """``messages`` is the conversation so far, ending with the user's turn."""
        prompt = build_prompt(messages, city=city, now=now)
        start = time.perf_counter()
        raw = self.backend.chat(prompt, temperature=0.0, max_tokens=self.max_tokens)
        return read_reply(raw, (time.perf_counter() - start) * 1000)
