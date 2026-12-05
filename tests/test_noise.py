import random

from htb.gen.noise import noisify, noisify_text
from htb.schema import Context, Example, Expected, Message, ToolCall

PROTECTED = ["kal", "parso", "saade", "baje", "hazaar", "Priya", "1500", "Delhi", "NDLS"]


def test_noise_changes_filler_but_never_label_carrying_words():
    text = "please Priya ko kal ya parso subah saade 7 baje dedh hazaar 1500 bhej do, Delhi NDLS nahi karo"
    for seed in range(50):
        out = noisify_text(text, random.Random(seed), p=1.0)
        for word in PROTECTED:
            assert word.lower() in out.lower()
    outs = {noisify_text(text, random.Random(s), p=1.0) for s in range(50)}
    assert any("plz" in o or "pls" in o for o in outs) and any("nhi" in o or "nai" in o for o in outs)


def test_phone_noise_keeps_names_numbers_and_date_words():
    text = "kal subah 7 baje Priya ko 1500 bhej do aur Delhi ka mausam kaisa hai batao please"
    outs = [noisify_text(text, random.Random(s), p=1.0, style="phone") for s in range(100)]
    for out in outs:
        low = out.lower()
        assert "kal" in low and "7" in low and "1500" in low and "priya" in low and "delhi" in low
    joined = " ".join(outs)
    assert any(w in joined for w in ("beje", "bje")) and any(w in joined for w in ("subh", "subha", "subeh"))
    assert " ." in joined                      # stray full stops appear
    assert any(len(o.split()) < len(text.split()) for o in outs)   # words run together sometimes


def test_only_roman_examples_get_a_noisy_copy():
    def ex(script, text):
        return Example(id="x", category="single", script=script,
                       context=Context(now="2026-11-26T10:00", city="Pune"),
                       messages=[Message(role="user", content=text)],
                       expected=Expected(action="call", tool_calls=[ToolCall(
                           name="check_balance", arguments={})]))
    assert noisify(ex("devanagari", "बैलेंस बताओ please"), random.Random(0)) is None
    copy = noisify(ex("roman", "please balance batao na"), random.Random(1), p=1.0)
    assert copy is not None and copy.meta["noisy"] and copy.expected.tool_calls[0].name == "check_balance"
