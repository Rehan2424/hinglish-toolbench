"""Request metrics for the live service, in Prometheus text format and as JSON.

Only counts and timings are kept: no message text, so the service never stores what users
type. ``GET /metrics`` can be scraped by Prometheus; ``GET /api/stats`` feeds the demo page.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque

LATENCY_BUCKETS_S = (0.25, 0.5, 1, 2, 4, 8, 16, 32)


class Metrics:
    def __init__(self, model_name: str = "model", window: int = 1000) -> None:
        self.model_name = model_name
        self.started = time.time()
        self._lock = threading.Lock()
        self.actions: Counter[str] = Counter()        # call | clarify | respond | error
        self.tool_calls: Counter[tuple[str, bool]] = Counter()  # (tool, valid)
        self.backend_errors = 0
        self.invalid_responses = 0                    # parsed, but a call failed validation
        self.buckets = [0] * len(LATENCY_BUCKETS_S)
        self.latency_sum = 0.0
        self.latency_count = 0
        self.recent: deque[float] = deque(maxlen=window)

    def record(self, result: dict) -> None:
        """Record one answered request (``Result.to_dict()``)."""
        seconds = float(result.get("latency_ms") or 0) / 1000
        with self._lock:
            self.actions[result.get("action", "error")] += 1
            for call in result.get("tool_calls") or []:
                self.tool_calls[(call.get("name", "?"), bool(call.get("valid")))] += 1
            if result.get("action") != "error" and not result.get("ok", True):
                self.invalid_responses += 1
            for i, edge in enumerate(LATENCY_BUCKETS_S):
                if seconds <= edge:
                    self.buckets[i] += 1
            self.latency_sum += seconds
            self.latency_count += 1
            self.recent.append(seconds)

    def record_backend_error(self) -> None:
        with self._lock:
            self.backend_errors += 1

    def stats(self) -> dict:
        with self._lock:
            lat = sorted(self.recent)
            total = sum(self.actions.values())

            def pct(q: float) -> float | None:
                return round(lat[min(len(lat) - 1, int(q * len(lat)))], 3) if lat else None

            return {
                "model": self.model_name,
                "uptime_s": round(time.time() - self.started),
                "requests": total,
                "actions": dict(self.actions),
                "backend_errors": self.backend_errors,
                "invalid_responses": self.invalid_responses,
                "latency_s": {"p50": pct(0.5), "p90": pct(0.9), "window": len(lat)},
            }

    def prometheus(self) -> str:
        with self._lock:
            out = [
                "# HELP htb_requests_total Answered chat requests by predicted action.",
                "# TYPE htb_requests_total counter",
            ]
            out += [f'htb_requests_total{{action="{a}"}} {n}' for a, n in sorted(self.actions.items())]
            out += [
                "# HELP htb_tool_calls_total Proposed tool calls by tool and schema validity.",
                "# TYPE htb_tool_calls_total counter",
            ]
            out += [f'htb_tool_calls_total{{tool="{t}",valid="{str(v).lower()}"}} {n}'
                    for (t, v), n in sorted(self.tool_calls.items())]
            out += [
                "# HELP htb_backend_errors_total Requests that failed because the model backend failed.",
                "# TYPE htb_backend_errors_total counter",
                f"htb_backend_errors_total {self.backend_errors}",
                "# HELP htb_invalid_responses_total Responses with at least one invalid tool call.",
                "# TYPE htb_invalid_responses_total counter",
                f"htb_invalid_responses_total {self.invalid_responses}",
                "# HELP htb_request_latency_seconds Model latency per request.",
                "# TYPE htb_request_latency_seconds histogram",
            ]
            out += [f'htb_request_latency_seconds_bucket{{le="{edge}"}} {n}'
                    for edge, n in zip(LATENCY_BUCKETS_S, self.buckets, strict=True)]
            out += [
                f'htb_request_latency_seconds_bucket{{le="+Inf"}} {self.latency_count}',
                f"htb_request_latency_seconds_sum {self.latency_sum:.3f}",
                f"htb_request_latency_seconds_count {self.latency_count}",
                "# HELP htb_uptime_seconds Seconds since the service started.",
                "# TYPE htb_uptime_seconds gauge",
                f"htb_uptime_seconds {time.time() - self.started:.0f}",
            ]
            return "\n".join(out) + "\n"
