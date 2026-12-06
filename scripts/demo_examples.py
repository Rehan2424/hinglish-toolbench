"""Check the demo's example requests, so a visitor who clicks one sees a correct answer.

    python scripts/demo_examples.py --base-url http://127.0.0.1:8080/v1 [--out results.json]
        # asks a llama.cpp server (any OpenAI-compatible endpoint) each request at six
        # dates and times of day; a request qualifies only if every answer is right
    python scripts/demo_examples.py --browser dist/web/test_results.json
        # scores a browser self-test run (?test=1) against the same gold answers

The gold answer of each request is written as a function of the current time ("kal" is
the day after "now", a time without a date is its next occurrence) and scored with the
benchmark's own evaluator. Requests that failed stay in the list, as a record.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from htb.eval.metrics import evaluate  # noqa: E402
from htb.schema import Example  # noqa: E402

TIMES = ["2026-12-07T09:10", "2026-12-09T14:40", "2026-12-11T19:55", "2026-12-12T06:15",
         "2026-12-13T23:30", "2026-12-08T01:30"]
CITY = "Delhi"


def day(now: datetime, days: int = 0) -> str:
    return (now + timedelta(days=days)).strftime("%Y-%m-%d")


def next_at(now: datetime, hh: int, mm: int) -> str:
    t = now.replace(hour=hh, minute=mm)
    return (t if t > now else t + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M")


def call(*calls: tuple[str, dict]) -> dict:
    return {"action": "call", "tool_calls": [{"name": n, "arguments": a} for n, a in calls]}


CLARIFY = {"action": "clarify", "tool_calls": []}
RESPOND = {"action": "respond", "tool_calls": []}

# text -> (category, script, gold answer as a function of "now")
CANDIDATES: dict[str, tuple[str, str, Callable[[datetime], dict]]] = {
    "kal subah 7 baje ke baad Delhi se Jaipur ki train dikhao, 3AC chahiye": ("single", "roman", lambda n: call(
        ("search_trains", {"source": "Delhi", "destination": "Jaipur", "date": day(n, 1),
                           "travel_class": "3A", "depart_after": "07:00"}))),
    "Priya ko dedh hazaar bhej do, dinner split": ("single", "roman", lambda n: call(
        ("transfer_money", {"recipient": "Priya", "amount": 1500, "note": "dinner split"}))),
    "शाम साढ़े 7 बजे मम्मी को कॉल करने का रिमाइंडर लगा दो": ("single", "devanagari", lambda n: call(
        ("set_reminder", {"title": "Call mummy", "remind_at": next_at(n, 19, 30)}))),
    "balance batao aur Rahul ko 500 bhejo": ("parallel", "roman", lambda n: call(
        ("check_balance", {}), ("transfer_money", {"recipient": "Rahul", "amount": 500}))),
    "Amit ko paise bhejne hain": ("clarify", "roman", lambda n: CLARIFY),
    "yahan ka mausam kaisa hai?": ("single", "roman", lambda n: call(("get_weather", {"city": CITY}))),
    "kal Pune mein baarish hogi kya?": ("single", "roman", lambda n: call(
        ("get_weather", {"city": "Pune", "date": day(n, 1)}))),
    "100 dollar kitne rupaye hote hain?": ("single", "roman", lambda n: call(
        ("convert_currency", {"amount": 100, "from_currency": "USD", "to_currency": "INR"}))),
    "बिजली का बिल भर दो": ("single", "devanagari", lambda n: call(("pay_bill", {"biller": "electricity"}))),
    "mere liye ek acchi si shayari likh do": ("irrelevant", "roman", lambda n: RESPOND),
    "subah 6 baje ka alarm laga do": ("single", "roman", lambda n: call(("set_alarm", {"time": "06:00"}))),
    "कल सुबह 6 बजे का अलार्म लगा दो": ("single", "devanagari", lambda n: call(("set_alarm", {"time": "06:00"}))),
    "PNR 4521873690 ka status batao": ("single", "roman", lambda n: call(
        ("check_pnr_status", {"pnr": "4521873690"}))),
    "9876543210 pe 299 ka recharge kar do": ("single", "roman", lambda n: call(
        ("recharge_mobile", {"phone_number": "9876543210", "amount": 299}))),
    "aas paas South Indian veg restaurant dikhao": ("single", "roman", lambda n: call(
        ("search_restaurants", {"cuisine": "South Indian", "veg_only": True}))),
    "राहुल को 2 हज़ार भेज दो": ("single", "devanagari", lambda n: call(
        ("transfer_money", {"recipient": "Rahul", "amount": 2000}))),
    "Track my last food order": ("single", "english", lambda n: call(("track_order", {}))),
    # Failed at some or all of the times (v3): not used in the demo.
    "Bombay se Delhi ki flight dekho 15 Jan ko, 2 log": ("single", "roman", lambda n: call(
        ("search_flights", {"source": "Mumbai", "destination": "Delhi", "date": "2027-01-15",
                            "passengers": 2}))),
    "Book an auto to the railway station": ("single", "english", lambda n: call(
        ("book_cab", {"drop": "railway station", "ride_type": "auto"}))),
    "railway station ke liye auto book karo": ("single", "roman", lambda n: call(
        ("book_cab", {"drop": "railway station", "ride_type": "auto"}))),
    "kl sbh 6bje ka alarm lga do plz": ("single", "roman", lambda n: call(("set_alarm", {"time": "06:00"}))),
    "Can you book a table for two at Taj tonight?": ("irrelevant", "english", lambda n: RESPOND),
}


def score(items: list[tuple[str, str, str]]) -> list[bool]:
    """items: (text, now, raw model output). Returns correctness per item."""
    examples, outputs = [], {}
    for i, (text, now, raw) in enumerate(items):
        category, script, gold = CANDIDATES[text]
        examples.append(Example.model_validate({
            "id": f"d{i}", "category": category, "script": script,
            "context": {"now": now, "city": CITY},
            "messages": [{"role": "user", "content": text}],
            "expected": gold(datetime.fromisoformat(now))}))
        outputs[f"d{i}"] = raw
    _, rows = evaluate(examples, outputs)
    return [r["correct"] for r in rows]


def ask_server(base_url: str) -> dict[str, list[dict]]:
    from htb.assistant import build_prompt
    from htb.llm import ChatClient

    client = ChatClient("local", "local", base_url=base_url,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    results: dict[str, list[dict]] = {t: [] for t in CANDIDATES}
    for now in TIMES:
        items = []
        for text in CANDIDATES:
            prompt = build_prompt([{"role": "user", "content": text}], city=CITY, now=now)
            items.append((text, now, client.chat(prompt, temperature=0.0, max_tokens=300)))
        for (text, _, raw), ok in zip(items, score(items), strict=True):
            results[text].append({"now": now, "correct": ok, "raw": raw})
        print(f"{now}: {sum(r[-1]['correct'] for r in results.values())}/{len(CANDIDATES)}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--base-url", help="OpenAI-compatible endpoint serving the model")
    src.add_argument("--browser", help="results of the page's self-test (?test=1)")
    ap.add_argument("--out", help="write every answer as JSON")
    args = ap.parse_args()

    if args.browser:
        run = json.loads(Path(args.browser).read_text(encoding="utf-8"))
        items = [(c["text"], c["now"], c["result"]["raw"]) for c in run["cases"]]
        ok = score(items)
        for (text, now, _), good in zip(items, ok, strict=True):
            print(f"{'ok  ' if good else 'WRONG'} {now}  {text}")
        print(f"{sum(ok)}/{len(ok)} correct")
        sys.exit(0 if all(ok) else 1)

    results = ask_server(args.base_url)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8",
                                  newline="\n")
    for text, rs in results.items():
        print(f"{sum(r['correct'] for r in rs)}/{len(rs)}  {text}")


if __name__ == "__main__":
    main()
