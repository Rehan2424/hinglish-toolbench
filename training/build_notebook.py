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
2. *Add-ons → Secrets* → add `HF_TOKEN` (a Hugging Face **write** token) and tick it. Predictions, adapters and
   the quantized model are then uploaded to private Hub repos as soon as each is ready.
3. *Save Version → Save & Run All (Commit)*: it runs in the background, so the browser can be closed.
   For each model: zero-shot predictions, LoRA fine-tuning, then predictions on the test set, its noisy
   copy and the Hinglish-FC external test. Then the 1.7B model is merged and exported to GGUF (Q4_K_M).
4. Download `results.zip` (predictions, adapters, training summaries) and score locally with `htb eval`.
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -U peft accelerate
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
ZERO_SHOT = False   # zero-shot base-model predictions (slow: base models ramble); when True they run after the LoRA steps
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

try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    HF_TOKEN = None
print('HF_TOKEN secret:', 'found' if HF_TOKEN else 'not set (results stay in /kaggle/working)')


def hub_upload(path, repo, repo_type='model'):
    # Upload a file or folder to a private Hugging Face repo, if a token is set.
    if not HF_TOKEN:
        return
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    if os.path.isdir(path):
        api.upload_folder(folder_path=path, repo_id=repo, repo_type=repo_type)
    else:
        api.upload_file(path_or_fileobj=path, path_in_repo=os.path.basename(path),
                        repo_id=repo, repo_type=repo_type)
    print('uploaded', path, '->', repo)


def count_lines(path):
    with open(path) as fh:
        return sum(1 for _ in fh)

sys.path.insert(0, BUNDLE)
print('bundle:', BUNDLE, '| data:', DATA)
TESTS = [t for t in ['test', 'test_noisy', 'hfc_test'] if os.path.exists(f'{DATA}/{t}.jsonl')]
for split in ['train', 'dev', 'test', 'test_noisy', 'hfc_test']:
    path = f'{DATA}/{split}.jsonl'
    print(split, count_lines(path) if os.path.exists(path) else 'missing')
""")

md("""
## 1. Zero-shot, fine-tuning and predictions for each model

With two GPUs (T4 x2) the two models run at the same time, one per GPU; with one GPU they
run one after the other. Each model's log is written to `/kaggle/working/<model>.log`.
""")
code("""
import time

import torch

# Qwen's 152K-token vocabulary makes the logits large: one example per step (with
# gradient accumulation) and expandable segments keep a T4's 15 GB enough.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def read_log(model):
    with open(f'{WORK}/{slug(model)}.log') as fh:
        return fh.read()


def pipeline(model):
    s, run_dir = slug(model), f'{WORK}/{slug(model)}-lora'
    steps = []
    steps.append(f'python {BUNDLE}/finetune.py --model {model} --train {DATA}/train.jsonl '
                 f'--dev {DATA}/dev.jsonl --out {run_dir} --epochs 2 --lr 2e-4 --lora-r 16 '
                 f'--batch-size 1 --grad-accum 16')
    steps += [f'python {BUNDLE}/predict.py --model {model} --adapter {run_dir}/adapter '
              f'--data {DATA}/{t}.jsonl --out {WORK}/preds/{s}-lora-{t}.jsonl --batch-size 8'
              for t in TESTS]
    if ZERO_SHOT:
        steps += [f'python {BUNDLE}/predict.py --model {model} --data {DATA}/{t}.jsonl '
                  f'--out {WORK}/preds/{s}-zeroshot-{t}.jsonl --batch-size 8 --max-new-tokens 200'
                  for t in TESTS if t != 'test_noisy']
    return ' && '.join(steps)

os.makedirs(f'{WORK}/preds', exist_ok=True)
n_gpu = torch.cuda.device_count()
print('GPUs:', n_gpu)
if n_gpu >= 2:
    procs = {m: subprocess.Popen(f'CUDA_VISIBLE_DEVICES={i} bash -c "{pipeline(m)}" '
                                 f'> {WORK}/{slug(m)}.log 2>&1', shell=True)
             for i, m in enumerate(MODELS[:2])}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(120)
        for m in procs:
            tail = read_log(m).strip().splitlines()[-1:] or ['']
            print(f'[{slug(m)}]', tail[0][-160:], flush=True)
    for m, p in procs.items():
        if p.returncode != 0:
            print(read_log(m)[-3000:])
            raise RuntimeError(f'{m} failed; see {WORK}/{slug(m)}.log')
else:
    for m in MODELS:
        run(f'bash -c "{pipeline(m)}"')
print('done:', sorted(os.listdir(f'{WORK}/preds')))
""")

code("""
run(f'cd {WORK} && zip -qr results.zip preds *-lora/adapter *-lora/train_summary.json *.log && ls -lh results.zip')
hub_upload(f'{WORK}/results.zip', f'{HF_USER}/hinglish-toolbench-results', repo_type='dataset')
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
for quant in ['Q4_K_M']:
    run(f'{WORK}/llama.cpp/build/bin/llama-quantize {gguf_dir}/{name}-F16.gguf {gguf_dir}/{name}-{quant}.gguf {quant}')
run(f'rm -rf {gguf_dir}/{name}-F16.gguf {merged} {WORK}/llama.cpp {WORK}/*-lora/checkpoint-* '
    f'&& ls -lh {gguf_dir} && du -sh {WORK}')
""")

md("## 3. Upload the adapters and the GGUF file to the Hugging Face Hub (private; needs HF_TOKEN)")
code("""
hub_upload(gguf_dir, f'{HF_USER}/{name}-GGUF')
for model in MODELS:
    hub_upload(f'{WORK}/{slug(model)}-lora/adapter', f'{HF_USER}/hinglish-toolbench-{slug(model)}-lora')
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("kaggle_finetune.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}")
