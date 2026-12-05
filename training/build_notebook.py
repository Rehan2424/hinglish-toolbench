"""Write training/kaggle_finetune.ipynb (run: python training/build_notebook.py).

The notebook is self-contained: the training scripts in this folder are written into it,
so changing them does not need a new version of the Kaggle dataset (which then only
holds the data). Each experiment gets its own Kaggle dataset and results repo, so a
new run never restores another run's adapters:

    python training/build_notebook.py --bundle hinglish-toolbench-bundle-v2 \
        --results hinglish-toolbench-results-v2 --out training/kaggle_finetune_v2.ipynb
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="hinglish-toolbench-bundle", help="Kaggle dataset name")
ap.add_argument("--results", default="hinglish-toolbench-results", help="Hugging Face dataset repo name")
ap.add_argument("--budget-min", type=int, default=240, help="training time budget per model")
ap.add_argument("--no-zero-shot", action="store_true", help="skip base-model predictions")
ap.add_argument("--out", default=str(HERE / "kaggle_finetune.ipynb"))
ARGS = ap.parse_args()
cells = []


def fill(text):
    return (text.replace("__BUNDLE__", ARGS.bundle).replace("__RESULTS__", ARGS.results)
            .replace("__BUDGET__", str(ARGS.budget_min))
            .replace("__ZERO_SHOT__", str(not ARGS.no_zero_shot)))


def md(text):
    text = fill(text)
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    text = fill(text)
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Hinglish ToolBench: LoRA fine-tuning and evaluation predictions

**Before running**
1. Settings (right panel): Accelerator → *GPU T4 x2*; Internet → *On*.
2. *Add Input* → the `__BUNDLE__` dataset (made by `scripts/make_kaggle_bundle.sh`).
3. *Add-ons → Secrets* → `HF_TOKEN` (a Hugging Face **write** token), with its box ticked for this notebook.

**Run:** *Save Version → Save & Run All (Commit)* runs in the background (the browser can be closed),
or *Run All* in the editor. The first cell stops at once if the token or the internet is missing.

**Nothing is kept only on Kaggle.** Every 10 minutes, and whenever a model finishes, predictions,
adapters, logs and training checkpoints are uploaded to a private Hugging Face dataset repo. If a
session ends early, run the notebook again: it downloads that state and continues from the newest
checkpoint and the last written prediction.

For each model: LoRA fine-tuning (sized to `TRAIN_BUDGET_MIN`), predictions on the test set, its noisy
copy and the Hinglish-FC external test, then zero-shot predictions of the base model.
The GGUF export for CPU inference runs locally from the uploaded adapter (`scripts/export_gguf.py`).
""")

code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -U peft accelerate
""")

code("""
import glob
import json
import os
import subprocess
import time

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

DATA = os.path.dirname(glob.glob('/kaggle/input/**/__BUNDLE__/**/train.jsonl', recursive=True)[0])
WORK = '/kaggle/working'
SCRIPTS = f'{WORK}/scripts'          # written by the %%writefile cells below
MODELS = ['Qwen/Qwen3-1.7B', 'Qwen/Qwen3-0.6B']
TRAIN_BUDGET_MIN = __BUDGET__  # per model; epochs/examples are lowered to fit
ZERO_SHOT = __ZERO_SHOT__  # base-model predictions, run after the fine-tuned ones
HF_USER = 'Rehan2424'
RESULTS_REPO = f'{HF_USER}/__RESULTS__'
os.makedirs(SCRIPTS, exist_ok=True)
os.makedirs(f'{WORK}/preds', exist_ok=True)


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


# Fail now, not after hours of training, if results could not be uploaded.
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
except Exception:
    HF_TOKEN = None
if not HF_TOKEN:
    raise RuntimeError('HF_TOKEN secret not found: Add-ons -> Secrets -> add HF_TOKEN and tick its box '
                       'for this notebook, then run again.')
api = HfApi(token=HF_TOKEN)
print('Hugging Face login OK:', api.whoami()['name'])
api.create_repo(RESULTS_REPO, repo_type='dataset', private=True, exist_ok=True)

TESTS = [t for t in ['test', 'test_noisy', 'hfc_test'] if os.path.exists(f'{DATA}/{t}.jsonl')]
for split in ['train', 'dev', 'test', 'test_noisy', 'hfc_test']:
    path = f'{DATA}/{split}.jsonl'
    print(split, count_lines(path) if os.path.exists(path) else 'missing')
""")

md("## Training and inference scripts (same as `training/` in the repository)")
for name in ["common.py", "finetune.py", "predict.py"]:
    code(f"%%writefile /kaggle/working/scripts/{name}\n" + (HERE / name).read_text(encoding="utf-8"))

md("## Sync with the Hugging Face Hub, and restore an earlier session")
code("""
SYNC_PATTERNS = ['preds/*.jsonl', '*.log', '*-lora/plan.json', '*-lora/train_summary.json',
                 '*-lora/adapter/*', '*-lora/checkpoint-*/*']


def sync():
    \"\"\"Upload new or changed results to the private results repo; True on success.\"\"\"
    try:
        api.upload_folder(folder_path=WORK, repo_id=RESULTS_REPO, repo_type='dataset',
                          allow_patterns=SYNC_PATTERNS, commit_message='sync')
        print('synced to', RESULTS_REPO, time.strftime('%H:%M'), flush=True)
        return True
    except Exception as e:
        print('sync failed, will retry:', str(e)[:300], flush=True)
        return False


def restore():
    \"\"\"Download what an earlier session uploaded: predictions, logs, adapters, and for a
    model still in training its newest complete checkpoint (plus the best one so far).\"\"\"
    files = api.list_repo_files(RESULTS_REPO, repo_type='dataset')
    want = [f for f in files if '/checkpoint-' not in f and not f.startswith('.')]
    for model in MODELS:
        s = slug(model)
        if any(f.startswith(f'{s}-lora/adapter/') for f in files):
            continue
        steps = sorted(int(f.split('/')[1].split('-')[1]) for f in files
                       if f.startswith(f'{s}-lora/checkpoint-') and f.endswith('/trainer_state.json'))
        if not steps:
            continue
        last = f'{s}-lora/checkpoint-{steps[-1]}'
        with open(hf_hub_download(RESULTS_REPO, f'{last}/trainer_state.json',
                                  repo_type='dataset', token=HF_TOKEN)) as fh:
            state = json.load(fh)
        dirs = {last}
        if state.get('best_model_checkpoint'):
            dirs.add(f"{s}-lora/{os.path.basename(state['best_model_checkpoint'])}")
        want += [f for f in files if any(f.startswith(d + '/') for d in dirs)]
        print(f'{s}: resuming from {last}')
    if want:
        snapshot_download(RESULTS_REPO, repo_type='dataset', local_dir=WORK, allow_patterns=want,
                          token=HF_TOKEN)
    print('restored', len(want), 'files;', 'predictions:', sorted(os.listdir(f'{WORK}/preds')))


restore()
""")

md("""
## Fine-tuning and predictions for each model

With two GPUs (T4 x2) the two models run at the same time, one per GPU; with one GPU they run
one after the other. Each model's log is `/kaggle/working/<model>.log`. Steps already done in an
earlier session are skipped.
""")
code("""
import torch

# Qwen's 152K-token vocabulary makes the logits large: one example per step (with
# gradient accumulation) and expandable segments keep a T4's 15 GB enough.
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def pipeline(model):
    s, run_dir = slug(model), f'{WORK}/{slug(model)}-lora'
    steps = [f'( [ -f {run_dir}/adapter/adapter_config.json ] || python {SCRIPTS}/finetune.py '
             f'--model {model} --train {DATA}/train.jsonl --dev {DATA}/dev.jsonl --out {run_dir} '
             f'--epochs 2 --lr 2e-4 --lora-r 16 --batch-size 1 --grad-accum 16 '
             f'--time-budget-min {TRAIN_BUDGET_MIN} --resume )']
    steps += [f'python {SCRIPTS}/predict.py --model {model} --adapter {run_dir}/adapter '
              f'--data {DATA}/{t}.jsonl --out {WORK}/preds/{s}-lora-{t}.jsonl --batch-size 8'
              for t in TESTS]
    if ZERO_SHOT:
        steps += [f'python {SCRIPTS}/predict.py --model {model} --data {DATA}/{t}.jsonl '
                  f'--out {WORK}/preds/{s}-zeroshot-{t}.jsonl --batch-size 8 --max-new-tokens 200'
                  for t in TESTS if t != 'test_noisy']
    return ' && '.join(steps)


def log_tail(model, n=1):
    path = f'{WORK}/{slug(model)}.log'
    if not os.path.exists(path):
        return ''
    with open(path, errors='replace') as fh:
        lines = fh.read().replace('\\r', '\\n').strip().splitlines()
    return '\\n'.join(lines[-n:])


queue, running, codes = list(MODELS), {}, {}
free_gpus = list(range(max(1, torch.cuda.device_count())))
print('GPUs:', torch.cuda.device_count())
tick = 0
while queue or running:
    while queue and free_gpus:
        model, gpu = queue.pop(0), free_gpus.pop(0)
        cmd = f'CUDA_VISIBLE_DEVICES={gpu} bash -c "{pipeline(model)}" >> {WORK}/{slug(model)}.log 2>&1'
        running[model] = (gpu, subprocess.Popen(cmd, shell=True))
    time.sleep(120)
    tick += 1
    for model, (gpu, proc) in list(running.items()):
        print(f'[{slug(model)}]', log_tail(model)[-160:], flush=True)
        if proc.poll() is not None:
            codes[model] = proc.returncode
            free_gpus.append(gpu)
            del running[model]
            print(f'{model} finished with exit code {proc.returncode}', flush=True)
            sync()
    if tick % 5 == 0:
        sync()
print('exit codes:', codes, '| predictions:', sorted(os.listdir(f'{WORK}/preds')))
""")

md("## Final upload")
code("""
uploaded = False
for _ in range(6):
    uploaded = sync()
    if uploaded:
        break
    time.sleep(60)
# A local copy for the Output panel; never stops the cell.
subprocess.run(f'cd {WORK} && zip -qr results.zip preds *-lora/adapter *-lora/*.json *.log; ls -lh results.zip',
               shell=True)
for model, rc in codes.items():
    if rc != 0:
        print(f'--- {model} failed; end of its log:')
        print(log_tail(model, 40))
if not uploaded:
    # Keep the session busy (an idle one is shut down and /kaggle/working is wiped) and
    # keep retrying; results.zip can also be downloaded from the Output panel meanwhile.
    print('Upload failed. Retrying every 5 minutes for up to 4 hours; meanwhile results.zip '
          'can be downloaded from the Output panel.', flush=True)
    for _ in range(48):
        time.sleep(300)
        if sync():
            uploaded = True
            break
if uploaded:
    run(f'rm -rf {WORK}/*-lora/checkpoint-*')   # already on the Hub; keeps the saved output small
    print('All results are in https://huggingface.co/datasets/' + RESULTS_REPO)
if any(rc != 0 for rc in codes.values()):
    raise RuntimeError(f'some runs failed: {codes}')
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(ARGS.out)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}")
