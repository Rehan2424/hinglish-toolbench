import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "retag_script", Path(__file__).resolve().parent.parent / "scripts" / "retag_script.py")
retag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(retag)


def ex(text, script="english"):
    return {"script": script, "messages": [{"role": "user", "content": text}]}


def test_hindi_grammar_becomes_roman():
    assert retag.tag(ex("Bhai mujhe October ke transactions check karne hai.")) == "roman"


def test_english_frame_stays_english():
    assert retag.tag(ex("Please search for some good North Indian restaurants in Model Town ji.")) == "english"
    assert retag.tag(ex("kal ka weather batao", script="roman")) == "roman"


def test_tie_keeps_the_original_tag():
    msg = "translate this hindi line to english: subah se light nahi hai yaar"
    assert retag.counts(ex(msg)) == (2, 2)
    assert retag.tag(ex(msg)) == "english"


def test_devanagari_is_untouched():
    assert retag.tag(ex("कल का मौसम बताओ", script="devanagari")) == "devanagari"
