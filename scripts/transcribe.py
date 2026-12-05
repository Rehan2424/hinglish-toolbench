"""Transcribe spoken requests (WhatsApp voice notes or one long recording) on CPU.

Runs Whisper (faster-whisper, large-v3-turbo, int8) locally, so audio never leaves the
machine. Each voice note becomes one request. A long recording is split into requests
at pauses of --gap seconds or more, or where the speaker says a separator word
("agla", "next").

    python scripts/transcribe.py --audio data/real/audio/papa --writer w3 --city Jaipur \
        --chat "data/real/audio/papa/WhatsApp Chat with Papa.txt" --writer-name Papa \
        --out data/real/w3_voice.jsonl

Request time ("Now", needed for kal / Monday): from the chat export's line for each
attachment if --chat is given, else from a WhatsApp file name (PTT-20261205-WA0003.opus
gives the date; --time sets the time of day), else --now. Writers are stored by id only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from htb.whatsapp import parse_export  # noqa: E402

AUDIO = {".opus", ".ogg", ".m4a", ".mp3", ".wav", ".aac", ".webm", ".mp4", ".amr"}
SEPARATORS = re.compile(r"^\W*(agla|agli|next|अगला|अगली)\W*$", re.IGNORECASE)
# Nudges Whisper towards romanized Hinglish rather than Devanagari.
ROMAN_PROMPT = ("kal subah 7 baje ka alarm laga do. Riya ko 500 rupaye bhej do. "
                "Jaipur se Delhi ki train dikhao parso ke liye. Mausam kaisa rahega?")


def file_times(chat: Path | None, writer_name: str | None) -> dict[str, datetime]:
    """attachment file name -> message time, from a WhatsApp export."""
    if not chat:
        return {}
    times = {}
    for m in parse_export(chat.read_text(encoding="utf-8")):
        if writer_name and m["sender"] != writer_name:
            continue
        found = re.search(r"([\w-]+\.(?:opus|ogg|m4a|mp3|wav|aac|amr))", m["text"], re.IGNORECASE)
        if found:
            times[found.group(1)] = m["time"]
    return times


def guess_time(path: Path, times: dict, default: str | None, hhmm: str) -> str:
    if path.name in times:
        return times[path.name].strftime("%Y-%m-%dT%H:%M")
    found = re.search(r"(20\d{2})(\d{2})(\d{2})", path.name)
    if found:
        return f"{found.group(1)}-{found.group(2)}-{found.group(3)}T{hhmm}"
    if default:
        return default
    raise SystemExit(f"no time for {path.name}: give --chat, --now, or a WhatsApp file name")


def split_requests(segments: list, gap: float) -> list[dict]:
    """Group words into requests at long pauses or separator words. Uses word timings:
    Whisper's segments can span a pause, because voice detection removes the silence
    before decoding."""
    groups, cur = [], []
    last_end = None
    for word in (w for s in segments for w in (s.words or [])):
        if SEPARATORS.match(word.word.strip()):
            if cur:
                groups.append(cur)
            cur, last_end = [], word.end
            continue
        if cur and last_end is not None and word.start - last_end >= gap:
            groups.append(cur)
            cur = []
        cur.append(word)
        last_end = word.end
    if cur:
        groups.append(cur)
    return [{"start": round(g[0].start, 1), "end": round(g[-1].end, 1),
             "text": "".join(w.word for w in g).strip()} for g in groups]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--audio", required=True, help="an audio file or a folder of them")
    ap.add_argument("--writer", required=True, help="anonymous id, e.g. w3")
    ap.add_argument("--city", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat", type=Path, help="WhatsApp export .txt (gives each note's time)")
    ap.add_argument("--writer-name", help="the speaker's name in the chat export")
    ap.add_argument("--now", help="request time for files with no other time, YYYY-MM-DDTHH:MM")
    ap.add_argument("--time", default="12:00", help="time of day when only a date is known")
    ap.add_argument("--gap", type=float, default=2.5, help="pause (s) that separates requests")
    ap.add_argument("--script", choices=["roman", "devanagari"], default="roman")
    ap.add_argument("--model", default="large-v3-turbo")
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    src = Path(args.audio)
    files = sorted(p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in AUDIO)
    if not files:
        raise SystemExit(f"no audio files in {src}")
    times = file_times(args.chat, args.writer_name)
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    out, n = [], 0
    for path in files:
        segments, info = model.transcribe(
            str(path), language="hi", beam_size=5, vad_filter=True, word_timestamps=True,
            vad_parameters={"min_silence_duration_ms": 700},
            initial_prompt=ROMAN_PROMPT if args.script == "roman" else None)
        requests = split_requests(list(segments), args.gap)
        now = guess_time(path, times, args.now, args.time)
        for r in requests:
            n += 1
            out.append({"id": f"{args.writer}-v{n:03d}", "writer": args.writer, "city": args.city,
                        "now": now, "kind": "request", "modality": "speech", "audio": path.name,
                        "start_s": r["start"], "end_s": r["end"], "text": r["text"]})
        print(f"{path.name}: {info.duration:.0f} s -> {len(requests)} request(s)", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"wrote {len(out)} requests from {len(files)} file(s) to {args.out}")


if __name__ == "__main__":
    main()
