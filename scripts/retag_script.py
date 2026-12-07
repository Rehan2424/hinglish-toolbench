"""Re-derive the script tag of Latin-script examples from the text itself.

The teacher was asked for "mostly Indian English with a few Hindi words" in the
`english` slice, but often wrote Hindi-grammar Hinglish instead. A message counts as
`english` when English function words outnumber Hindi ones in the user's turns, and
`roman` (romanized Hinglish) when Hindi ones do; a tie keeps the original tag.
Devanagari examples are left alone.

    python scripts/retag_script.py data/test.jsonl            # report only
    python scripts/retag_script.py data/test.jsonl --write    # rewrite tags in place
"""

import argparse
import json
import re
from collections import Counter

_EN_WORDS = """the a an to for of in on at is are was be can could would will me my i you your it its
this that and or with from by some any what how when where which near need want find show
send book check tell set add create schedule order search pay transfer recharge convert"""
_HI_WORDS = """ka ki ke ko se mein mai hai hain ho tha thi kar kr karo kardo krdo karna karni karne
kariye kijiye dijiye de dena dedo batao bata btao bataiye dikhao dikha dikhado dikhaiye bhej
bhejo bhejna lagao laga lagana lagado rakh rakhna rakho na ji wala wali wale liye pe par tak
aur bhi mera meri mere mujhe apna kya kitna kitne kitni toh hoga hogi rahega chahiye karke
krke jana jaana hona"""
EN = set(_EN_WORDS.split())
HI = set(_HI_WORDS.split())
WORD = re.compile(r"[a-z]+")


def counts(ex: dict) -> tuple[int, int]:
    text = " ".join(m["content"] for m in ex["messages"] if m["role"] == "user").lower()
    words = WORD.findall(text)
    return sum(w in EN for w in words), sum(w in HI for w in words)


def tag(ex: dict) -> str:
    if ex["script"] == "devanagari":
        return "devanagari"
    en, hi = counts(ex)
    if en == hi:
        return ex["script"]  # a tie keeps the generator's tag
    return "english" if en > hi else "roman"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    with open(args.path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    moves = Counter()
    for ex in rows:
        new = tag(ex)
        if new != ex["script"]:
            moves[f"{ex['script']} -> {new}"] += 1
            ex.setdefault("meta", {})["script_retagged"] = f"{ex['script']}->{new}"
            ex["script"] = new
    print(dict(moves), dict(Counter(ex["script"] for ex in rows)))
    if args.write:
        with open(args.path, "w", encoding="utf-8") as f:
            for ex in rows:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
