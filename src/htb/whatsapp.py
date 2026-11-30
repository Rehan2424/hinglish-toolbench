"""Read a WhatsApp chat export into timestamped messages for labelling.

Real users type requests to the collector on WhatsApp, one request per message. Each
message's timestamp becomes the example's "Now", so "kal" or "coming Friday" resolve
against the moment it was written. Writers are stored by id (w1, w2, ...), never by name.

    python -m htb.whatsapp --export writer1.txt --writer-name "Mummy" --writer-id w1 \
        --city Bhopal --out data/real/w1_messages.jsonl

Handles Android (``30/11/26, 9:41 pm - Name: text``) and iOS
(``[30/11/26, 9:41:05 PM] Name: text``) exports, multi-line messages, and 12/24-hour time.
Dates are read day-first, as Indian phones write them.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

_LINE = re.compile(
    r"^\[?(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),?\s+(?P<time>\d{1,2}:\d{2}(?::\d{2})?)"
    r"(?:\s*(?P<ampm>[aApP]\.?\s?[mM]\.?))?\]?\s*(?:-\s*)?(?P<sender>[^:]+?):\s(?P<text>.*)$"
)
_SKIP = ("<media omitted>", "this message was deleted", "you deleted this message",
         "messages and calls are end-to-end encrypted", "null")


def _timestamp(date: str, time: str, ampm: str | None) -> datetime:
    day, month, year = (int(x) for x in date.split("/"))
    year += 2000 if year < 100 else 0
    parts = [int(x) for x in time.split(":")]
    hour, minute = parts[0], parts[1]
    if ampm:
        pm = ampm.lower().startswith("p")
        hour = hour % 12 + (12 if pm else 0)
    return datetime(year, month, day, hour, minute)


def parse_export(text: str) -> list[dict]:
    """Messages as ``{"time": datetime, "sender": str, "text": str}``, in order."""
    text = text.replace(" ", " ").replace("‎", "").replace("﻿", "")
    messages: list[dict] = []
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if m:
            messages.append({"time": _timestamp(m["date"], m["time"], m["ampm"]),
                             "sender": m["sender"].strip(), "text": m["text"].strip()})
        elif messages and line.strip():
            messages[-1]["text"] += "\n" + line.strip()   # continuation of a multi-line message
    return [m for m in messages if m["text"].strip().lower() not in _SKIP]


def to_records(messages: list[dict], writer_name: str, writer_id: str, city: str) -> list[dict]:
    """One record per message, in order. The writer's messages are user turns; the
    collector's replies (playing the app in a back-and-forth) are kept as ``app`` turns
    so multi-turn examples can be rebuilt when labelling."""
    out = []
    for i, m in enumerate(messages, 1):
        out.append({"id": f"{writer_id}-{i:03d}", "writer": writer_id, "city": city,
                    "now": m["time"].strftime("%Y-%m-%dT%H:%M"),
                    "role": "user" if m["sender"] == writer_name else "app",
                    "text": m["text"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", required=True, help="WhatsApp 'Export chat' .txt file")
    ap.add_argument("--writer-name", required=True, help="the writer's name as it appears in the export")
    ap.add_argument("--writer-id", required=True, help="anonymous id stored in the data, e.g. w1")
    ap.add_argument("--city", required=True, help="the writer's city (the default for 'my city')")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    messages = parse_export(Path(args.export).read_text(encoding="utf-8"))
    senders = sorted({m["sender"] for m in messages})
    if args.writer_name not in senders:
        raise SystemExit(f"{args.writer_name!r} not found; senders in the export: {senders}")
    records = to_records(messages, args.writer_name, args.writer_id, args.city)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_user = sum(r["role"] == "user" for r in records)
    print(f"wrote {len(records)} messages ({n_user} from {args.writer_id}) to {args.out}")


if __name__ == "__main__":
    main()
