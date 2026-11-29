"""Write training/kaggle_finetune.ipynb (run: python training/build_notebook.py)."""

import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Hinglish ToolBench: LoRA fine-tuning, evaluation predictions and GGUF export

**Settings (right panel):** Accelerator → *GPU T4 x2* (or P100); Internet → *On*.

1. *Add Input* → your uploaded `hinglish-toolbench-bundle` dataset (made by `scripts/make_kaggle_bundle.sh`).
2. Optional: *Add-ons → Secrets* → add `HF_TOKEN` (a Hugging Face **write** token). The last step then uploads
   the adapters and the quantized model to the Hub, so nothing large has to be downloaded.
3. *Run All*. For each model: zero-shot predictions, LoRA fine-tuning, predictions with the adapter.
   Then the 1.7B model is merged and exported to GGUF (Q4_K_M and Q8_0) for CPU inference.
4. Download `results.zip` (predictions, adapters, training summaries) and score locally with `htb eval`.
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -U peft accelerate huggingface_hub
""")

code("""
import glob
import os
import subprocess
import sys

BUNDLE = os.path.dirname(glob.glob('/kaggle/input/**/finetune.py', recursive=True)[0])
DATA = os.path.dirname(glob.glob('/kaggle/input/**/train.jsonl', recursive=True)[0])
WORK = '/kaggle/working'
MODELS = ['Qwen/Qwen3-1.7B', 'Qwen/Qwen3-0.6B']   # the 1.7B model is the one exported to GGUF
ZERO_SHOT = True                                   # same prompt, no fine-tuning, for the before/after table
HF_USER = 'Rehan2424'

def run(cmd):
    \"\"\"Run a shell command and stream its output; stop the notebook if it fails.\"\"\"
    print('$', cmd, flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end='')
    if proc.wait() != 0:
        raise RuntimeError(f'command failed: {cmd}')

def slug(model):
    return model.split('/')[-1].lower()

def count_lines(path):
    with open(path) as fh:
        return sum(1 for _ in fh)

sys.path.insert(0, BUNDLE)
print('bundle:', BUNDLE, '| data:', DATA)
for split in ['train', 'dev', 'test']:
    path = f'{DATA}/{split}.jsonl'
    print(split, count_lines(path) if os.path.exists(path) else 'missing')
""")

md("## 1. Zero-shot, fine-tuning and predictions for each model")
code("""
for model in MODELS:
    run_dir = f'{WORK}/{slug(model)}-lora'
    if ZERO_SHOT:
        run(f'python {BUNDLE}/predict.py --model {model} --data {DATA}/test.jsonl '
            f'--out {WORK}/preds/{slug(model)}-zeroshot.jsonl --batch-size 8')
    run(f'python {BUNDLE}/finetune.py --model {model} --train {DATA}/train.jsonl --dev {DATA}/dev.jsonl '
        f'--out {run_dir} --epochs 2 --lr 2e-4 --lora-r 16 --batch-size 4 --grad-accum 4')
    run(f'python {BUNDLE}/predict.py --model {model} --adapter {run_dir}/adapter '
        f'--data {DATA}/test.jsonl --out {WORK}/preds/{slug(model)}-lora.jsonl --batch-size 8')
""")

code("""
run(f'cd {WORK} && zip -qr results.zip preds *-lora/adapter *-lora/train_summary.json && ls -lh results.zip')
""")

md("## 2. Merge the 1.7B adapter and export GGUF for CPU inference (llama.cpp)")
code("""
import torch
from common import dtype_kwarg
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = MODELS[0]
name = f'hinglish-toolbench-{slug(base_model)}'
merged, gguf_dir = f'{WORK}/merged', f'{WORK}/gguf'
os.makedirs(gguf_dir, exist_ok=True)

base = AutoModelForCausalLM.from_pretrained(base_model, **dtype_kwarg(torch.float16))
model = PeftModel.from_pretrained(base, f'{WORK}/{slug(base_model)}-lora/adapter').merge_and_unload()
model.save_pretrained(merged, safe_serialization=True)
AutoTokenizer.from_pretrained(f'{WORK}/{slug(base_model)}-lora/adapter').save_pretrained(merged)
del model, base

run(f'git clone -q --depth 1 https://github.com/ggml-org/llama.cpp {WORK}/llama.cpp')
run(f'pip install -q {WORK}/llama.cpp/gguf-py sentencepiece')
run(f'python {WORK}/llama.cpp/convert_hf_to_gguf.py {merged} --outtype f16 --outfile {gguf_dir}/{name}-F16.gguf')
run(f'cmake -S {WORK}/llama.cpp -B {WORK}/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null '
    f'&& cmake --build {WORK}/llama.cpp/build --target llama-quantize -j 4 > /dev/null')
for quant in ['Q4_K_M', 'Q8_0']:
    run(f'{WORK}/llama.cpp/build/bin/llama-quantize {gguf_dir}/{name}-F16.gguf {gguf_dir}/{name}-{quant}.gguf {quant}')
run(f'rm -rf {gguf_dir}/{name}-F16.gguf {merged} {WORK}/llama.cpp && ls -lh {gguf_dir}')
""")

md("## 3. Optional: upload adapters and GGUF files to the Hugging Face Hub")
code("""
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    token = None

if not token:
    print('No HF_TOKEN secret: skipping upload. Download the files from the Output tab instead.')
else:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    repo = f'{HF_USER}/{name}-GGUF'
    api.create_repo(repo, exist_ok=True, private=True)
    api.upload_folder(folder_path=gguf_dir, repo_id=repo)
    print('uploaded', repo)
    for model in MODELS:
        repo = f'{HF_USER}/hinglish-toolbench-{slug(model)}-lora'
        api.create_repo(repo, exist_ok=True, private=True)
        api.upload_folder(folder_path=f'{WORK}/{slug(model)}-lora/adapter', repo_id=repo)
        print('uploaded', repo)
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("kaggle_finetune.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}")
