#!/usr/bin/env bash
# Package the training mix, the test sets and the training scripts into one folder to
# upload as a Kaggle dataset.
#
#   scripts/make_kaggle_bundle.sh data/splits data/test.jsonl [data/external]
#
# train.jsonl = our verified data (shuffled tool subsets) + noisy copies of part of it
#               + external rows (xLAM, Hinglish-TOP train) if an external folder is given
# test.jsonl, test_noisy.jsonl (robustness), hfc_test.jsonl (Hinglish-FC external test)
set -euo pipefail

SPLITS=$1            # folder with train.jsonl and dev.jsonl (htb split output)
TEST=$2              # final test set (htb apply-review output)
EXT=${3:-}           # data/external from scripts/prepare_external.py, optional
OUT=${OUT:-dist/kaggle_bundle}
HTB=${HTB:-htb}
PY=${PY:-python}
NOISE_FRAC=${NOISE_FRAC:-0.3}
NOISE_STYLE=${NOISE_STYLE:-chat}   # chat: shortcuts; phone: also typos, autocorrect, run-together words
TMP="$OUT/.tmp"

rm -rf "$OUT" && mkdir -p "$TMP"
$HTB export-sft --examples "$SPLITS/train.jsonl" --out "$TMP/ours.jsonl" --vary-tools
$HTB noisify --examples "$SPLITS/train.jsonl" --out "$TMP/noisy_examples.jsonl" --mode copies \
    --frac "$NOISE_FRAC" --style "$NOISE_STYLE" --seed 1
$HTB export-sft --examples "$TMP/noisy_examples.jsonl" --out "$TMP/noisy.jsonl" --vary-tools --seed 1
parts=("$TMP/ours.jsonl" "$TMP/noisy.jsonl")
if [ -n "$EXT" ]; then
    parts+=("$EXT/xlam_train.jsonl" "$EXT/top_train.jsonl")
    cp "$EXT/hfc_test.jsonl" "$OUT/hfc_test.jsonl"
fi
$PY - "$OUT/train.jsonl" "${parts[@]}" <<'EOF'
import json, random, sys
from collections import Counter
rows = [json.loads(line) for path in sys.argv[2:] for line in open(path, encoding="utf-8") if line.strip()]
random.Random(0).shuffle(rows)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({"id": r["id"], "messages": r["messages"]}, ensure_ascii=False) + "\n")
print("train mix:", len(rows), dict(Counter(r.get("source", "ours") for r in rows)))
EOF

$HTB export-sft --examples "$SPLITS/dev.jsonl" --out "$OUT/dev.jsonl"
$HTB export-sft --examples "$TEST" --out "$OUT/test.jsonl"
$HTB noisify --examples "$TEST" --out "$TMP/test_noisy_examples.jsonl" --mode changed --seed 2
$HTB export-sft --examples "$TMP/test_noisy_examples.jsonl" --out "$OUT/test_noisy.jsonl"
cp training/common.py training/finetune.py training/predict.py "$OUT/"
rm -rf "$TMP"
# Data version: what went into this bundle, so a trained model can be traced to its data.
$PY - "$OUT" "$SPLITS" "$TEST" "${EXT:-}" "$NOISE_FRAC" "$NOISE_STYLE" <<'EOF'
import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
out, splits, test, ext, frac, style = sys.argv[1:]
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
files = {}
for p in sorted(Path(out).iterdir()):
    if p.is_file() and p.name != "MANIFEST.json":
        data = p.read_bytes()
        files[p.name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                         **({"rows": data.count(b"\n")} if p.suffix == ".jsonl" else {})}
manifest = {"created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "git_commit": commit,
            "inputs": {"splits": splits, "test": test, "external": ext or None},
            "noise": {"frac": float(frac), "style": style}, "files": files}
Path(out, "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
print("manifest:", {k: v.get("rows") for k, v in files.items() if "rows" in v})
EOF
wc -l "$OUT"/*.jsonl
echo "bundle ready in $OUT; upload it as a Kaggle dataset named hinglish-toolbench-bundle"
