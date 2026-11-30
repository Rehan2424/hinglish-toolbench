"""Generate predictions with a base model or a LoRA adapter.

Reads chat JSONL (from `htb export-sft`), drops the final assistant turn, and writes
``{"id", "output", "latency_s"}`` rows that `htb eval` scores directly.

    python training/predict.py --model Qwen/Qwen3-1.7B --adapter outputs/qwen3-1.7b-lora/adapter \
        --data data/sft/test.jsonl --out preds/qwen3-1.7b-lora.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import dtype_kwarg, pick_dtype, prompt_text, read_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = ap.parse_args()

    # Resume: keep the rows already written (dropping a line cut off by a lost
    # session) and predict only the rest.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                kept.append(json.loads(line))
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
                       encoding="utf-8")
    done = {r["id"] for r in kept}
    rows = [r for r in read_jsonl(args.data)[: args.limit] if r["id"] not in done]
    if not rows:
        print(f"{out}: all {len(done)} rows already predicted")
        return

    tok = AutoTokenizer.from_pretrained(args.adapter or args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cuda = torch.cuda.is_available()
    dtype = pick_dtype(args.precision)
    print(f"device {'cuda' if cuda else 'cpu'}, dtype {dtype}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **dtype_kwarg(dtype),
                                                 device_map={"": 0} if cuda else None)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()

    with open(args.out, "a", encoding="utf-8") as f:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start: start + args.batch_size]
            prompts = [prompt_text(tok, r["messages"][:-1]) for r in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            per_example = (time.time() - t0) / len(batch)
            new_tokens = gen[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(batch, new_tokens, strict=True):
                text = tok.decode(ids, skip_special_tokens=True).strip()
                f.write(json.dumps({"id": r["id"], "output": text,
                                    "latency_s": round(per_example, 3)}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{start + len(batch)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
