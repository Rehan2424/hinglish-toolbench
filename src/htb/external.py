"""Outside datasets: extra training data and an external test.

* xLAM function-calling-60k (Salesforce, CC-BY-4.0): English requests over thousands of
  different tools. A small share in training keeps the model able to read tool lists it
  has never seen.
* Hinglish-TOP (Google Research, Apache-2.0): human-written Hinglish requests with
  intent/slot parses. Its **train** split becomes tool calls whose arguments are the
  user's exact words, using the tool definitions published with Hinglish-FC.
* Hinglish-FC test (Vashistha 2026, Apache-2.0 / CC-BY-4.0): an external test. Its
  tools are shown in our prompt format; ``ask_user`` maps to our ``clarify`` action
  and "no tool" to ``respond``.

Every converted row is in the chat format of ``htb export-sft``, so the same training
and prediction scripts work unchanged.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from .eval.parse import parse_prediction
from .lexicon import CITIES
from .prompting import render_system
from .schema import Context

# --------------------------------------------------------------------------- helpers


def random_context(rng: random.Random) -> Context:
    start = datetime(2026, 11, 1, 7, 0)
    dt = start + timedelta(days=rng.randint(0, 150), minutes=10 * rng.randint(0, 90))
    return Context(now=dt.strftime("%Y-%m-%dT%H:%M"), city=rng.choice(CITIES))


def chat_row(row_id: str, system: str, user_turns: list[dict], target: dict, **extra) -> dict:
    return {"id": row_id, "messages": [{"role": "system", "content": system}, *user_turns,
                                       {"role": "assistant",
                                        "content": json.dumps(target, ensure_ascii=False)}],
            **extra}


def openai_tool_to_schema(tool: dict) -> dict:
    fn = tool.get("function", tool)
    return {"name": fn["name"], "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}})}


# --------------------------------------------------------------------------- xLAM

_XLAM_TYPES = {"str": "string", "string": "string", "int": "integer", "integer": "integer",
               "float": "number", "number": "number", "bool": "boolean", "boolean": "boolean"}


def xlam_tool_to_schema(tool: dict) -> dict:
    props, required = {}, []
    for name, spec in (tool.get("parameters") or {}).items():
        raw = str(spec.get("type", "str"))
        base = raw.split(",")[0].strip().lower()
        if base.startswith(("list", "array")):
            prop: dict[str, Any] = {"type": "array"}
            inner = re.search(r"\[(\w+)", raw)
            if inner and inner.group(1).lower() in _XLAM_TYPES:
                prop["items"] = {"type": _XLAM_TYPES[inner.group(1).lower()]}
        elif base.startswith(("dict", "object")):
            prop = {"type": "object"}
        else:
            prop = {"type": _XLAM_TYPES.get(base, "string")}
        if spec.get("description"):
            prop["description"] = str(spec["description"]).strip()
        default = spec.get("default")
        if default not in (None, ""):
            prop["default"] = default
        elif "optional" not in raw.lower():
            required.append(name)
        props[name] = prop
    return {"name": tool["name"], "description": tool.get("description", ""),
            "parameters": {"type": "object", "properties": props, "required": required}}


XLAM_DECLINE = "Sorry, none of the available tools can do that."


def xlam_to_sft(rows: list[dict], n_call: int, n_none: int, seed: int = 0,
                max_tools: int = 4, max_calls: int = 3) -> list[dict]:
    rng = random.Random(seed)
    usable = []
    for r in rows:
        tools, answers = json.loads(r["tools"]), json.loads(r["answers"])
        if 1 <= len(tools) <= max_tools and 1 <= len(answers) <= max_calls:
            usable.append((r, tools, answers))
    rng.shuffle(usable)
    out = []
    for r, tools, answers in usable[:n_call]:
        schemas = [xlam_tool_to_schema(t) for t in tools]
        rng.shuffle(schemas)
        target = {"action": "call", "tool_calls": [{"name": a["name"], "arguments": a["arguments"]}
                                                   for a in answers]}
        out.append(chat_row(f"xlam-{r['id']}", render_system(random_context(rng), schemas),
                            [{"role": "user", "content": r["query"]}], target, source="xlam"))
    # no-tool turns: a query paired with another row's tools that share no tool name
    pool = usable[n_call:]
    for i in range(min(n_none, len(pool) - 1)):
        r, _, answers = pool[i]
        _, other_tools, _ = pool[-1 - i]
        if {a["name"] for a in answers} & {t["name"] for t in other_tools}:
            continue
        schemas = [xlam_tool_to_schema(t) for t in other_tools]
        out.append(chat_row(f"xlam-none-{r['id']}", render_system(random_context(rng), schemas),
                            [{"role": "user", "content": r["query"]}],
                            {"action": "respond", "message": XLAM_DECLINE}, source="xlam"))
    return out


# --------------------------------------------------------------------------- Hinglish-TOP


def parse_top(parse: str) -> tuple[str, dict[str, str]]:
    """'[IN:CREATE_ALARM [SL:DATE_TIME kal 7 baje ] alarm laga do ]' ->
    ('CREATE_ALARM', {'DATE_TIME': 'kal 7 baje'}). Top-level slots only; a nested
    parse inside a slot contributes its words to that slot's value."""
    tokens = parse.split()
    intent, slots = "", {}
    stack: list[tuple[str, list[str]]] = []
    for tok in tokens:
        if tok.startswith("[IN:") or tok.startswith("[SL:"):
            stack.append((tok[1:], []))
        elif tok == "]":
            label, words = stack.pop()
            if label.startswith("IN:") and not stack:
                intent = label[3:]
            elif label.startswith("SL:") and len(stack) == 1:
                slots[label[3:]] = " ".join(words).rstrip(".?!").strip()
            if stack:
                stack[-1][1].extend(words)
        elif stack:
            stack[-1][1].append(tok)
    return intent, slots


TOP_DECLINE = "Sorry, yeh main abhi nahi kar sakta."


def top_to_sft(rows: list[dict], tools_by_domain: dict[str, list[dict]], n: int, seed: int = 0
               ) -> tuple[list[dict], Counter]:
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    out, skipped = [], Counter()
    for i, r in enumerate(rows):
        if len(out) >= n:
            break
        domain = r["domain"]
        tools = [openai_tool_to_schema(t) for t in tools_by_domain.get(domain, [])]
        by_name = {t["name"]: t for t in tools}
        intent, slots = parse_top(r["cs_parse"])
        if not intent or not tools:
            skipped["unparsed"] += 1
            continue
        if intent.startswith("UNSUPPORTED"):
            target = {"action": "respond", "message": TOP_DECLINE}
        else:
            tool = by_name.get(intent.lower())
            if tool is None:
                skipped["unknown intent"] += 1
                continue
            params = tool["parameters"].get("properties", {})
            args = {k.lower(): v for k, v in slots.items()}
            if not set(args) <= set(params):
                skipped["slot not in tool"] += 1
                continue
            target = {"action": "call", "tool_calls": [{"name": tool["name"], "arguments": args}]}
        rng.shuffle(tools)
        out.append(chat_row(f"top-train-{i:05d}", render_system(random_context(rng), tools),
                            [{"role": "user", "content": r["cs_query"]}], target,
                            source="hinglish_top", domain=domain))
    return out, skipped


# --------------------------------------------------------------------------- Hinglish-FC

_TODAY = re.compile(r"Today is \w+, (\d{4}-\d{2}-\d{2})")


def hfc_to_eval(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        system = r["messages"][0]["content"]
        m = _TODAY.search(system)
        now = f"{m.group(1)}T10:00" if m else "2027-01-01T10:00"
        tools = [openai_tool_to_schema(t) for t in r["tools"]
                 if openai_tool_to_schema(t)["name"] != "ask_user"]
        exp = r["expected"]
        if exp["type"] == "tool_call":
            target = {"action": "call", "tool_calls": exp["calls"]}
        elif exp["type"] == "clarify":
            target = {"action": "clarify", "message": ""}
        else:
            target = {"action": "respond", "message": ""}
        user_turns = [m for m in r["messages"][1:] if m["role"] != "system"]
        out.append(chat_row(r["id"], render_system(Context(now=now, city="Delhi"), tools),
                            user_turns, target, source=r["source"], domain=r.get("domain")))
    return out


def _norm(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = " ".join(value.split()).lower()
        digits = s.replace(",", "")
        try:
            return float(digits)
        except ValueError:
            return s
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, dict):
        return {k: _norm(v) for k, v in value.items()}
    return value


def _calls_match(gold: list[dict], pred: list[dict]) -> bool:
    key = lambda c: (c["name"], json.dumps(_norm(c.get("arguments", {})), sort_keys=True))  # noqa: E731
    return Counter(map(key, gold)) == Counter(map(key, pred))


def score_external(rows: list[dict], outputs: dict[str, str]) -> dict:
    """Exact-match scoring in the spirit of the Hinglish-FC scorer, by source."""
    stats: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        gold = json.loads(r["messages"][-1]["content"])
        pred = parse_prediction(outputs.get(r["id"], ""))
        for group in ("all", r.get("source", "all")):
            s = stats[group]
            s["n"] += 1
            s[f"gold_{gold['action']}"] += 1
            if pred is None:
                continue
            s["action_ok"] += pred.action == gold["action"]
            if gold["action"] == "call" and pred.action == "call":
                names_ok = Counter(c["name"] for c in gold["tool_calls"]) == Counter(
                    c["name"] for c in pred.tool_calls)
                s["tools_ok"] += names_ok
                s["correct"] += names_ok and _calls_match(gold["tool_calls"], pred.tool_calls)
            elif gold["action"] == pred.action:
                s["correct"] += 1
                s[f"{gold['action']}_ok"] += 1
    report = {}
    for group, s in stats.items():
        n = s["n"]
        report[group] = {
            "n": n,
            "turn_correct": round(s["correct"] / n, 4),
            "action_accuracy": round(s["action_ok"] / n, 4),
            "tool_selection": round(s["tools_ok"] / s["gold_call"], 4) if s["gold_call"] else None,
            "clarify": f"{s['clarify_ok']}/{s['gold_clarify']}",
            "no_tool": f"{s['respond_ok']}/{s['gold_respond']}",
        }
    return report
