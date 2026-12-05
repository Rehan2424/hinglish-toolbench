"""Command line entry point: ``htb <command>``."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from .io import read_jsonl, write_jsonl
from .schema import Example


def _client(args: argparse.Namespace):
    from .llm import ChatClient, load_dotenv

    load_dotenv()
    return ChatClient(args.provider, args.model, base_url=args.base_url,
                      requests_per_minute=args.rpm, timeout=args.timeout,
                      extra_body=json.loads(args.extra) if args.extra else None)


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--provider", required=True, help="gemini | groq | openrouter | openai | local")
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=None, help="override the provider URL")
    p.add_argument("--rpm", type=float, default=None, help="requests-per-minute cap")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=float, default=180.0, help="seconds per request")
    p.add_argument("--extra", default=None,
                   help='extra JSON fields for the request, e.g. \'{"reasoning_effort": "low"}\'')


def _load_examples(path: str) -> list[Example]:
    return [Example.model_validate(row) for row in read_jsonl(path)]


def _style_examples(path: str | None) -> dict[str, list[str]]:
    if not path or not Path(path).exists():
        return {}
    by_script: dict[str, list[str]] = {}
    for ex in _load_examples(path):
        by_script.setdefault(ex.script, []).append(ex.messages[0].content)
    rng = random.Random(0)
    return {k: rng.sample(v, min(4, len(v))) for k, v in by_script.items()}


def cmd_tools(args: argparse.Namespace) -> None:
    from .tools import TOOLS

    for t in TOOLS.values():
        print(json.dumps(t.json_schema(), ensure_ascii=False))


def cmd_scenarios(args: argparse.Namespace) -> None:
    from .gen.sampler import build_scenarios

    weights = None
    if args.weights:
        weights = {k: float(v) for k, v in (kv.split("=") for kv in args.weights.split(","))}
    scenarios = build_scenarios(args.n, args.seed, prefix=args.prefix, weights=weights)
    n = write_jsonl(args.out, (s.model_dump() for s in scenarios))
    print(f"wrote {n} scenarios to {args.out}")
    print(dict(Counter(s.category for s in scenarios)))


def cmd_generate(args: argparse.Namespace) -> None:
    from .gen.pipeline import generate
    from .gen.sampler import Scenario

    scenarios = [Scenario.model_validate(r) for r in read_jsonl(args.scenarios)]
    if args.limit:
        scenarios = scenarios[: args.limit]
    imitate = None
    if args.imitate and args.imitate.endswith(".txt"):     # one message per line
        imitate = [ln.strip() for ln in Path(args.imitate).read_text(encoding="utf-8").splitlines()
                   if ln.strip()]
    elif args.imitate:
        imitate = [ex.messages[0].content for ex in _load_examples(args.imitate)]
    stats = generate(scenarios, _client(args), args.out, args.rejects, workers=args.workers,
                     temperature=args.temperature,
                     style_examples=_style_examples(args.style_examples),
                     imitate=imitate, imitate_k=args.imitate_k,
                     teacher_name=f"{args.provider}/{args.model}")
    print(dict(stats))


def cmd_verify(args: argparse.Namespace) -> None:
    from .gen.pipeline import verify

    verifiers = [(f"{args.provider}/{args.model}", _client(args))]
    for spec in args.fallback or []:
        provider, _, model = spec.partition(":")
        if not model:
            raise SystemExit(f"--fallback must look like provider:model, got {spec!r}")
        fb = argparse.Namespace(**{**vars(args), "provider": provider, "model": model,
                                   "extra": None, "rpm": args.fallback_rpm})
        verifiers.append((f"{provider}/{model}", _client(fb)))
    stats = verify(_load_examples(args.examples), verifiers, args.out, args.rejects,
                   workers=args.workers, max_tokens=args.max_tokens)
    print(dict(stats))


def cmd_predict(args: argparse.Namespace) -> None:
    from .gen.pipeline import predict

    stats = predict(_load_examples(args.examples), _client(args), args.out, workers=args.workers,
                    max_tokens=args.max_tokens)
    print(dict(stats))


def cmd_eval(args: argparse.Namespace) -> None:
    from .eval.metrics import evaluate, to_markdown

    examples = _load_examples(args.examples)
    if args.oracle:
        from .prompting import render_target

        outputs = {e.id: render_target(e.expected) for e in examples}
    else:
        rows = list(read_jsonl(args.predictions))
        outputs = {r["id"]: r["output"] for r in rows}
    report, per_example = evaluate(examples, outputs)
    if not args.oracle:
        lat = sorted(r["latency_s"] for r in rows if "latency_s" in r and r["id"] in outputs)
        if lat:
            report["latency_s"] = {"n": len(lat), "median": lat[len(lat) // 2],
                                   "p90": lat[min(len(lat) - 1, int(0.9 * len(lat)))],
                                   "mean": round(sum(lat) / len(lat), 3)}
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.details:
        write_jsonl(args.details, per_example)
    print(to_markdown(report, title=args.title or Path(args.predictions or "oracle").stem))


def cmd_compare(args: argparse.Namespace) -> None:
    """One results table for several models, on the examples every model has answered."""
    from .eval.metrics import evaluate

    examples = _load_examples(args.examples)
    runs = []
    for spec in args.predictions:
        name, _, path = spec.rpartition("=") if "=" in spec else (Path(spec).stem, "", spec)
        rows = {r["id"]: r for r in read_jsonl(path)}
        runs.append((name, rows))
    common = set.intersection(*(set(rows) for _, rows in runs)) if runs else set()
    examples = [e for e in examples if e.id in common]
    if not examples:
        raise SystemExit("no example has a prediction from every model")

    def pct(v):
        return "-" if v is None else f"{100 * v:.1f}"

    scripts = sorted({e.script for e in examples})
    head = (["model", "task acc (95% CI)"] + scripts
            + ["arg F1", "false-call", "parse", "latency p50 (s)"])
    lines = [f"n = {len(examples)} examples answered by every model", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    reports = []
    for name, rows in runs:
        report, _ = evaluate(examples, {i: r["output"] for i, r in rows.items()})
        o = report["overall"]
        lo, hi = o["task_accuracy_ci95"]
        lat = sorted(rows[e.id]["latency_s"] for e in examples if "latency_s" in rows[e.id])
        cells = [name, f"{pct(o['task_accuracy'])} ({pct(lo)}–{pct(hi)})"]
        cells += [pct(report["by_script"].get(s, {}).get("task_accuracy")) for s in scripts]
        cells += [pct(o["arg_f1"]), pct(o["false_call_rate"]), pct(o["parse_rate"]),
                  f"{lat[len(lat) // 2]:.2f}" if lat else "-"]
        lines.append("| " + " | ".join(cells) + " |")
        reports.append((name, report))
    if args.phenomena:
        tags = sorted({t for _, r in reports for t in r["by_phenomenon"]})
        lines += ["", "| phenomenon | n | " + " | ".join(n for n, _ in reports) + " |",
                  "|" + "---|" * (len(reports) + 2)]
        for t in tags:
            n = reports[0][1]["by_phenomenon"].get(t, {}).get("n", 0)
            accs = [pct(r["by_phenomenon"].get(t, {}).get("task_accuracy")) for _, r in reports]
            lines.append(f"| {t} | {n} | " + " | ".join(accs) + " |")
    print("\n".join(lines))


def cmd_eval_external(args: argparse.Namespace) -> None:
    from .external import score_external

    rows = list(read_jsonl(args.data))
    outputs = {}
    for spec in args.predictions:
        name, _, path = spec.rpartition("=") if "=" in spec else (Path(spec).stem, "", spec)
        outputs[name] = {r["id"]: r["output"] for r in read_jsonl(path)}
    keys = ["n", "turn_correct", "action_accuracy", "tool_selection", "clarify", "no_tool"]
    print("| model | source | " + " | ".join(keys) + " |")
    print("|" + "---|" * (len(keys) + 2))
    for name, out in outputs.items():
        report = score_external(rows, out)
        for group in sorted(report, key=lambda g: (g != "all", g)):
            cells = [f"{100 * v:.1f}" if isinstance(v, float) else str(v) for v in
                     (report[group][k] for k in keys)]
            print(f"| {name} | {group} | " + " | ".join(cells) + " |")


def cmd_noisify(args: argparse.Namespace) -> None:
    from .gen.noise import noisify

    rng = random.Random(args.seed)
    out, noisy = [], 0
    for ex in _load_examples(args.examples):
        copy = noisify(ex, rng, style=args.style) if rng.random() < args.frac else None
        noisy += copy is not None
        if args.mode == "replace":        # every example, noisy where possible
            out.append(copy or ex)
        elif copy is not None and args.mode == "copies":   # extra training rows
            out.append(copy.model_copy(update={"id": f"{ex.id}~n"}))
        elif copy is not None:           # "changed": noisy test rows, same ids
            out.append(copy)
    n = write_jsonl(args.out, (e.model_dump() for e in out))
    print(f"wrote {n} examples ({noisy} noisy) to {args.out}")


def cmd_export_sft(args: argparse.Namespace) -> None:
    from .sft import to_sft

    rng = random.Random(args.seed)
    rows = [to_sft(ex, rng, vary_tools=args.vary_tools) for ex in _load_examples(args.examples)]
    n = write_jsonl(args.out, rows)
    print(f"wrote {n} chat examples to {args.out}")


def cmd_stats(args: argparse.Namespace) -> None:
    examples = _load_examples(args.examples)
    print(f"{len(examples)} examples")
    for key in ("category", "script"):
        print(key, dict(Counter(getattr(e, key) for e in examples)))
    tools = Counter(c.name for e in examples for c in e.expected.tool_calls)
    print("tools", dict(tools.most_common()))


def cmd_split(args: argparse.Namespace) -> None:
    from .splits import dedupe, dedupe_key, split_train_dev

    pool = [ex for path in args.examples for ex in _load_examples(path)]
    exclude = {dedupe_key(e) for p in (args.exclude or []) for e in _load_examples(p)}
    unique = dedupe(pool, exclude)
    train, dev = split_train_dev(unique, args.dev_frac, args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    write_jsonl(Path(args.out_dir) / "train.jsonl", (e.model_dump() for e in train))
    write_jsonl(Path(args.out_dir) / "dev.jsonl", (e.model_dump() for e in dev))
    print(f"{len(pool)} in, {len(pool) - len(unique)} duplicates/overlaps dropped, "
          f"train {len(train)}, dev {len(dev)}")


def cmd_review(args: argparse.Namespace) -> None:
    from .splits import dedupe, render_review_html

    examples = dedupe([ex for path in args.examples for ex in _load_examples(path)])
    if args.limit:
        examples = examples[: args.limit]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.audit_frac is not None:
        from .splits import plan_review

        examples, auto = plan_review(examples, args.primary, args.audit_frac, args.seed)
        auto_path = Path(args.out).with_suffix(".auto.jsonl")
        write_jsonl(auto_path, (e.model_dump() for e in auto))
        reasons = Counter(e.meta["review_reason"] for e in examples)
        print(f"{len(auto)} accepted without review ({auto_path}); to review: {dict(reasons)}")
    suggestions = (json.loads(Path(args.suggestions).read_text(encoding="utf-8"))
                   if args.suggestions else None)
    Path(args.out).write_text(render_review_html(examples, args.title, suggestions), encoding="utf-8")
    write_jsonl(Path(args.out).with_suffix(".candidates.jsonl"), (e.model_dump() for e in examples))
    print(f"review page with {len(examples)} examples: {args.out}")


def cmd_apply_review(args: argparse.Namespace) -> None:
    from .splits import apply_review

    candidates = _load_examples(args.candidates)
    decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
    accepted, stats = apply_review(candidates, decisions, reviewer=args.reviewer)
    auto = [ex for path in (args.auto or []) for ex in _load_examples(path)]
    write_jsonl(args.out, (e.model_dump() for e in accepted + auto))
    print(stats)
    if auto:
        print(f"plus {len(auto)} accepted without review -> {len(accepted) + len(auto)} examples")
    if stats.get("audit_reviewed"):
        n, err = stats["audit_reviewed"], stats.get("audit_errors", 0)
        print(f"audit of verifier-confirmed examples: {err}/{n} needed a fix or were rejected "
              f"({100 * err / n:.1f}%)")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .server import create_app

    app = create_app(_client(args), model_name=args.name or args.model)
    uvicorn.run(app, host=args.host, port=args.port)


def cmd_mcp(args: argparse.Namespace) -> None:
    from .mcp_server import build_server

    build_server(_client(args)).run()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="htb", description="Hinglish tool-calling benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tools", help="print tool schemas")
    p.set_defaults(fn=cmd_tools)

    p = sub.add_parser("scenarios", help="sample labelled scenarios (no LLM needed)")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefix", default="s")
    p.add_argument("--out", required=True)
    p.add_argument("--weights", help="category weights, e.g. single=40,irrelevant=30,parallel=10")
    p.set_defaults(fn=cmd_scenarios)

    p = sub.add_parser("generate", help="teacher model phrases scenarios as user messages")
    p.add_argument("--scenarios", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rejects", required=True)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--style-examples", default="data/seed/examples.jsonl")
    p.add_argument("--imitate", default=None,
                   help="examples file with one real writer's messages; the teacher copies their "
                        "typing habits (several are shown per request, sampled per scenario)")
    p.add_argument("--imitate-k", type=int, default=5)
    _add_model_args(p)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("verify", help="round-trip check with a second model")
    p.add_argument("--examples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rejects", required=True)
    _add_model_args(p)
    p.add_argument("--fallback", action="append", metavar="PROVIDER:MODEL",
                   help="extra verifier tried in order on mismatches (repeatable)")
    p.add_argument("--fallback-rpm", type=float, default=3.5)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("predict", help="run a model on examples")
    p.add_argument("--examples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=1500)
    _add_model_args(p)
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("eval", help="score predictions")
    p.add_argument("--examples", required=True)
    p.add_argument("--predictions")
    p.add_argument("--oracle", action="store_true", help="score the gold answers (sanity check)")
    p.add_argument("--report", help="write the JSON report here")
    p.add_argument("--details", help="write per-example scores (JSONL) here")
    p.add_argument("--title")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("compare", help="results table for several models")
    p.add_argument("--examples", required=True)
    p.add_argument("--predictions", nargs="+", required=True, metavar="[NAME=]PATH")
    p.add_argument("--phenomena", action="store_true", help="also slice by Hinglish phenomenon")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("split", help="dedupe and split verified data into train/dev")
    p.add_argument("--examples", nargs="+", required=True)
    p.add_argument("--exclude", nargs="*", help="files whose messages must not appear (test)")
    p.add_argument("--dev-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("review", help="build an offline HTML page for hand-checking examples")
    p.add_argument("--examples", nargs="+", required=True)
    p.add_argument("--out", required=True, help="HTML file to write")
    p.add_argument("--title", default="Hinglish ToolBench: test set review")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--audit-frac", type=float, default=None,
                   help="review only flagged examples plus this share of verifier-confirmed ones")
    p.add_argument("--primary", default="gemma-4-31b", help="primary verifier name (substring)")
    p.add_argument("--suggestions", help="decisions JSON to show as hints (the reviewer still decides)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("apply-review", help="build the test set from exported review decisions")
    p.add_argument("--candidates", required=True)
    p.add_argument("--decisions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--auto", nargs="*", help="examples accepted without review (from review --audit-frac)")
    p.add_argument("--reviewer", default="human",
                   help="who made the decisions, stored in each example's meta (e.g. human, llm)")
    p.set_defaults(fn=cmd_apply_review)

    p = sub.add_parser("eval-external", help="score predictions on an external test (Hinglish-FC)")
    p.add_argument("--data", required=True, help="converted test, e.g. data/external/hfc_test.jsonl")
    p.add_argument("--predictions", nargs="+", required=True, metavar="[NAME=]PATH")
    p.set_defaults(fn=cmd_eval_external)

    p = sub.add_parser("noisify", help="add chat-style spelling noise (labels stay valid)")
    p.add_argument("--examples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frac", type=float, default=1.0, help="share of examples to make noisy")
    p.add_argument("--mode", choices=["replace", "copies", "changed"], default="replace",
                   help="replace: all examples, noisy where possible; copies: only noisy copies "
                        "with new ids (augmentation); changed: only noisy rows, same ids (robustness test)")
    p.add_argument("--style", choices=["chat", "phone"], default="chat",
                   help="chat: shortcuts (nahi -> nhi); phone: also spelling variants, autocorrect "
                        "look-alikes, words run together, stray full stops")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_noisify)

    p = sub.add_parser("export-sft", help="render examples as chat data for fine-tuning")
    p.add_argument("--examples", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vary-tools", action="store_true",
                   help="show a shuffled subset of tools per example (training only)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_export_sft)

    p = sub.add_parser("stats", help="dataset composition")
    p.add_argument("--examples", required=True)
    p.set_defaults(fn=cmd_stats)

    p = sub.add_parser("serve", help="HTTP API and demo page")
    _add_model_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--name", help="model name shown in the demo")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("mcp", help="MCP server over stdio")
    _add_model_args(p)
    p.set_defaults(fn=cmd_mcp)

    args = parser.parse_args(argv)
    if args.command == "eval" and not (args.oracle or args.predictions):
        parser.error("eval needs --predictions or --oracle")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args.fn(args)


if __name__ == "__main__":
    main()
