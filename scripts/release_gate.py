"""Release gate: promote a new model only if it does not get worse.

    python scripts/release_gate.py --examples data/test.jsonl \
        --candidate v3=preds/v3-test.jsonl --baseline v1=preds/v1-test.jsonl \
        [--real data/real/real_test.jsonl --candidate-real ... --baseline-real ...] \
        [--record reports/releases/v3.json]

Checks, each on the same examples for both models (paired):
- overall task accuracy: the candidate must not be significantly worse (exact McNemar);
- every category (single, parallel, multi-turn, clarify, irrelevant) and script: no
  significant drop, so a gain in one area cannot hide a loss in another;
- the share of replies that parse as a response object stays above --min-parse;
- if real-user predictions are given, the same no-significant-drop check on them.
Exit code 0 means pass. --record writes the evidence as JSON (the release record).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from htb.eval.metrics import evaluate  # noqa: E402
from htb.io import read_jsonl  # noqa: E402
from htb.schema import Example  # noqa: E402


def mcnemar(wins: int, losses: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def per_example(examples: list[Example], path: str) -> dict[str, dict]:
    outputs = {r["id"]: r["output"] for r in read_jsonl(path)}
    _, rows = evaluate([e for e in examples if e.id in outputs], outputs)
    return {r["id"]: r for r in rows}


def compare(examples: list[Example], cand: dict, base: dict, alpha: float, label: str) -> list[dict]:
    """One check per slice: overall, each category, each script."""
    ids = [e.id for e in examples if e.id in cand and e.id in base]
    by = {e.id: e for e in examples}
    slices: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        slices["overall"].append(i)
        slices[f"category={by[i].category}"].append(i)
        slices[f"script={by[i].script}"].append(i)
    checks = []
    for name, sl in slices.items():
        c = sum(cand[i]["correct"] for i in sl)
        b = sum(base[i]["correct"] for i in sl)
        wins = sum(cand[i]["correct"] and not base[i]["correct"] for i in sl)
        losses = sum(base[i]["correct"] and not cand[i]["correct"] for i in sl)
        p = mcnemar(wins, losses)
        worse = losses > wins and p < alpha
        checks.append({"set": label, "slice": name, "n": len(sl),
                       "candidate": round(100 * c / len(sl), 1), "baseline": round(100 * b / len(sl), 1),
                       "wins": wins, "losses": losses, "p": round(p, 4),
                       "status": "FAIL" if worse else "pass"})
    return checks


def load(path: str) -> list[Example]:
    return [Example.model_validate(r) for r in read_jsonl(path)]


def name_path(s: str) -> tuple[str, str]:
    name, _, path = s.partition("=")
    return (name, path) if path else (Path(s).stem, s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", required=True, help="test set (gold labels)")
    ap.add_argument("--candidate", required=True, help="name=predictions.jsonl of the new model")
    ap.add_argument("--baseline", required=True, help="name=predictions.jsonl of the current release")
    ap.add_argument("--real", help="real-user test set (optional)")
    ap.add_argument("--candidate-real")
    ap.add_argument("--baseline-real")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-parse", type=float, default=0.99)
    ap.add_argument("--record", help="write the release record (JSON) here")
    args = ap.parse_args()

    examples = load(args.examples)
    (cn, cp), (bn, bp) = name_path(args.candidate), name_path(args.baseline)
    cand, base = per_example(examples, cp), per_example(examples, bp)
    checks = compare(examples, cand, base, args.alpha, "test")

    parse_rate = sum(r["parsed"] for r in cand.values()) / max(1, len(cand))
    checks.append({"set": "test", "slice": "parse rate", "n": len(cand),
                   "candidate": round(100 * parse_rate, 1), "baseline": None,
                   "status": "pass" if parse_rate >= args.min_parse else "FAIL"})

    if args.real and args.candidate_real and args.baseline_real:
        real = load(args.real)
        rc, rb = per_example(real, args.candidate_real), per_example(real, args.baseline_real)
        checks += [c for c in compare(real, rc, rb, args.alpha, "real users") if c["slice"] == "overall"]

    passed = all(c["status"] == "pass" for c in checks)
    print(f"Release gate: {cn} (candidate) vs {bn} (current release)\n")
    print("| set | slice | n | candidate | baseline | +/- | p | status |")
    print("|---|---|---|---|---|---|---|---|")
    for c in checks:
        diff = f"+{c['wins']}/-{c['losses']}" if "wins" in c else ""
        print(f"| {c['set']} | {c['slice']} | {c['n']} | {c['candidate']} | {c['baseline'] if c['baseline'] is not None else ''} "
              f"| {diff} | {c.get('p', '')} | {c['status']} |")
    print(f"\n{'PASS' if passed else 'FAIL'}: {cn} {'can' if passed else 'cannot'} replace {bn}.")

    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        Path(args.record).write_text(json.dumps({
            "candidate": cn, "baseline": bn, "passed": passed,
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "alpha": args.alpha, "checks": checks,
        }, indent=2), encoding="utf-8", newline="\n")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
