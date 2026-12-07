import importlib.util
import json
from pathlib import Path

from htb.schema import Example

_spec = importlib.util.spec_from_file_location(
    "release_dataset", Path(__file__).resolve().parent.parent / "scripts" / "release_dataset.py")
rel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rel)


def _row(**kw):
    row = {"id": "t001", "category": "single", "script": "english",
           "context": {"now": "2026-12-01T10:00", "city": "Pune"},
           "messages": [{"role": "user", "content": "Bhai kal ka weather batao"}],
           "expected": {"action": "call", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]},
           "meta": {"imitated": True}}
    row.update(kw)
    return row


def test_flat_row_has_a_fixed_shape():
    r = rel.flat(Example.model_validate(_row()))
    assert set(r) == {"id", "category", "script", "now", "city", "messages", "action", "tool_calls",
                      "style_imitation", "human_reviewed", "meta"}
    assert json.loads(r["tool_calls"]) == [{"name": "get_weather", "arguments": {"city": "Pune"}}]
    assert r["style_imitation"] is True and r["human_reviewed"] is False
    assert json.loads(r["meta"]) == {"imitated": True}


def test_retag_records_the_change():
    r = rel.retag(_row())
    assert r["script"] == "roman"
    assert r["meta"]["script_retagged"] == "english->roman"
    assert rel.retag(_row(script="devanagari"))["script"] == "devanagari"
