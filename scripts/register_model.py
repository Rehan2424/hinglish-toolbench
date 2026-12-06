"""Model registry: one record per trained model version, in reports/registry.json.

    python scripts/register_model.py --id qwen3-1.7b-v3 --base Qwen/Qwen3-1.7B --prompt v1 \
        --summary <run>/train_summary.json --bundle dist/kaggle_bundle_v3 \
        --artifact models/x-Q8_0.gguf --hub user/repo \
        --metric test=data/test.jsonl:preds/x-test.jsonl --gate reports/releases/x.json
    python scripts/register_model.py --table      # print the registry as a markdown table

A record ties a model to the exact data it was trained on (sha256 of the training file),
its training settings, its files (sha256), its scores and its release-gate result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
REGISTRY = ROOT / "reports" / "registry.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def score(examples_path: str, preds_path: str) -> dict:
    from htb.eval.metrics import evaluate
    from htb.io import read_jsonl
    from htb.schema import Example

    outputs = {r["id"]: r["output"] for r in read_jsonl(preds_path)}
    examples = [Example.model_validate(r) for r in read_jsonl(examples_path)]
    report, _ = evaluate([e for e in examples if e.id in outputs], outputs)
    o = report["overall"]
    return {"n": o["n"], "task_accuracy": round(100 * o["task_accuracy"], 1),
            "ci95": [round(100 * x, 1) for x in o["task_accuracy_ci95"]],
            "false_call_rate": round(100 * o["false_call_rate"], 1) if o.get("false_call_rate") is not None else None}


def table(reg: dict) -> str:
    metrics = sorted({m for r in reg.values() for m in r.get("metrics", {})})
    lines = ["| model | base | prompt | train rows | " + " | ".join(metrics) + " | gate |",
             "|---|---|---|---|" + "---|" * len(metrics) + "---|"]
    for rid, r in reg.items():
        cells = [rid, r.get("base", ""), r.get("prompt", ""), str(r.get("data", {}).get("train_rows", ""))]
        cells += [str(r["metrics"][m]["task_accuracy"]) if m in r.get("metrics", {}) else "" for m in metrics]
        gate = r.get("gate")
        cells.append("" if gate is None else ("pass" if gate["passed"] else "FAIL") + f" vs {gate['baseline']}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id")
    ap.add_argument("--base")
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--summary", help="train_summary.json from training/finetune.py")
    ap.add_argument("--bundle", help="training bundle folder (train.jsonl, optional MANIFEST.json)")
    ap.add_argument("--artifact", action="append", default=[], help="model file to fingerprint")
    ap.add_argument("--hub", help="Hugging Face repo with the published files")
    ap.add_argument("--metric", action="append", default=[], help="name=examples.jsonl:predictions.jsonl")
    ap.add_argument("--gate", help="release record from scripts/release_gate.py")
    ap.add_argument("--note")
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()

    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    if args.table:
        print(table(reg))
        return
    if not args.id:
        raise SystemExit("--id is required")

    rec = reg.get(args.id, {})
    rec.update({"base": args.base or rec.get("base"), "prompt": args.prompt,
                "registered": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")})
    if args.summary:
        s = json.loads(Path(args.summary).read_text(encoding="utf-8"))
        a = s.get("args", {})
        rec["training"] = {k: s.get(k) for k in ("epochs", "precision", "train_minutes", "eval_loss",
                                                 "train_examples", "dev_examples")}
        rec["training"].update({k: a.get(k) for k in ("lr", "lora_r", "lora_alpha", "lora_dropout",
                                                      "batch_size", "grad_accum", "max_len", "seed")})
    if args.bundle:
        b = Path(args.bundle)
        train = b / "train.jsonl"
        rows = sum(1 for line in train.read_text(encoding="utf-8").splitlines() if line.strip())
        rec["data"] = {"bundle": b.name, "train_sha256": sha256(train), "train_rows": rows}
        if (b / "MANIFEST.json").exists():
            rec["data"]["manifest_git_commit"] = json.loads((b / "MANIFEST.json").read_text())["git_commit"]
    if args.artifact:
        rec["artifacts"] = [{"file": Path(p).name, "bytes": Path(p).stat().st_size, "sha256": sha256(Path(p))}
                            for p in args.artifact]
    if args.hub:
        rec["hub"] = args.hub
    metrics = rec.get("metrics", {})
    for spec in args.metric:
        name, _, paths = spec.partition("=")
        ex, _, preds = paths.partition(":")
        metrics[name] = score(ex, preds)
    if metrics:
        rec["metrics"] = metrics
    if args.gate:
        gate = Path(args.gate).resolve()
        g = json.loads(gate.read_text(encoding="utf-8"))
        rec["gate"] = {"baseline": g["baseline"], "passed": g["passed"], "date": g["date"],
                       "record": gate.relative_to(ROOT.resolve()).as_posix()
                       if gate.is_relative_to(ROOT.resolve()) else str(gate)}
    if args.note:
        rec["note"] = args.note
    reg[args.id] = rec
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2), encoding="utf-8", newline="\n")
    print(f"registered {args.id}")
    print(table(reg))


if __name__ == "__main__":
    main()
