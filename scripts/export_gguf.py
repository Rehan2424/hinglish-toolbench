"""Merge a LoRA adapter into its base model and export a quantized GGUF for llama.cpp.

Runs on CPU (about 8 GB of RAM for a 1.7B model). Needs ``pip install torch transformers
peft sentencepiece``, a llama.cpp source checkout for ``convert_hf_to_gguf.py`` and a
``llama-quantize`` binary (both from the same llama.cpp release).

    python scripts/export_gguf.py --base Qwen/Qwen3-1.7B \
        --adapter results/qwen3-1.7b-lora/adapter --out models \
        --name hinglish-toolbench-qwen3-1.7b \
        --llama-cpp-src ../llama.cpp --quantize ../llama.cpp/build/bin/llama-quantize

Writes ``<out>/<name>-Q4_K_M.gguf``; the merged Hugging Face checkpoint and the F16 GGUF
are temporary unless --keep is given.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base model id or path")
    ap.add_argument("--adapter", required=True, help="LoRA adapter directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--name", required=True, help="file name stem, e.g. hinglish-toolbench-qwen3-1.7b")
    ap.add_argument("--llama-cpp-src", required=True, help="llama.cpp source checkout")
    ap.add_argument("--quantize", required=True, help="path to the llama-quantize binary")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--keep", action="store_true", help="keep the merged checkpoint and F16 GGUF")
    args = ap.parse_args()

    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged = out / f"{args.name}-merged"
    f16 = out / f"{args.name}-F16.gguf"
    final = out / f"{args.name}-{args.quant}.gguf"

    dtype_key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    base = AutoModelForCausalLM.from_pretrained(args.base, **{dtype_key: torch.float16})
    model = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    model.save_pretrained(merged, safe_serialization=True)
    # Training checkpoints hold only the adapter; the tokenizer is the base model's.
    has_tok = (Path(args.adapter) / "tokenizer_config.json").exists()
    AutoTokenizer.from_pretrained(args.adapter if has_tok else args.base).save_pretrained(merged)
    del model, base
    print(f"merged -> {merged}", flush=True)

    convert = Path(args.llama_cpp_src) / "convert_hf_to_gguf.py"
    subprocess.run([sys.executable, str(convert), str(merged), "--outtype", "f16",
                    "--outfile", str(f16)], check=True)
    subprocess.run([args.quantize, str(f16), str(final), args.quant], check=True)
    if not args.keep:
        f16.unlink()
        shutil.rmtree(merged)
    print(f"wrote {final} ({final.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
