import json

from htb.external import _calls_match, hfc_to_eval, parse_top, score_external, xlam_tool_to_schema
from htb.prompting import compact_signature


def test_parse_top_top_level_slots_and_nested_words():
    intent, slots = parse_top("[IN:CREATE_ALARM [SL:DATE_TIME kal subah 7 baje ] ka alarm "
                              "[SL:ALARM_NAME gym ] laga do ]")
    assert intent == "CREATE_ALARM" and slots == {"DATE_TIME": "kal subah 7 baje", "ALARM_NAME": "gym"}
    intent, slots = parse_top("[IN:GET_EVENT [SL:LOCATION [IN:GET_LOCATION [SL:CATEGORY_LOCATION "
                              "park ] ] ] mein kya hai ? ]")
    assert intent == "GET_EVENT" and slots == {"LOCATION": "park"}


def test_xlam_schema_conversion():
    tool = {"name": "std", "description": "Std dev.", "parameters": {
        "numbers": {"description": "Values.", "type": "List[float]"},
        "ddof": {"description": "Delta.", "type": "int, optional", "default": ""}}}
    schema = xlam_tool_to_schema(tool)
    assert schema["parameters"]["required"] == ["numbers"]
    sig = compact_signature(schema)
    assert "numbers: list[number]" in sig and "ddof?: int" in sig


def test_hfc_conversion_and_scoring():
    row = {"id": "t1", "source": "template", "domain": "banking",
           "messages": [{"role": "system", "content": "Today is Friday, 2027-11-26. Use tools."},
                        {"role": "user", "content": "balance batao"}],
           "tools": [{"type": "function", "function": {"name": "check_balance", "description": "x",
                      "parameters": {"type": "object", "properties": {}}}},
                     {"type": "function", "function": {"name": "ask_user", "description": "y",
                      "parameters": {"type": "object", "properties": {}}}}],
           "expected": {"type": "tool_call", "calls": [{"name": "check_balance", "arguments": {}}]}}
    conv = hfc_to_eval([row])[0]
    system = conv["messages"][0]["content"]
    assert "check_balance" in system and "ask_user" not in system and "2027-11-26T10:00" in system
    good = json.dumps({"action": "call", "tool_calls": [{"name": "check_balance", "arguments": {}}]})
    bad = json.dumps({"action": "respond", "message": "no"})
    assert score_external([conv], {"t1": good})["all"]["turn_correct"] == 1.0
    assert score_external([conv], {"t1": bad})["all"]["turn_correct"] == 0.0


def test_argument_normalisation():
    gold = [{"name": "pay", "arguments": {"amount": 150000, "to": "Priya  Sharma"}}]
    assert _calls_match(gold, [{"name": "pay", "arguments": {"amount": "1,50,000", "to": "priya sharma"}}])
    assert not _calls_match(gold, [{"name": "pay", "arguments": {"amount": 1500, "to": "Priya Sharma"}}])
