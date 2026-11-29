#!/usr/bin/env bash
# Upload the bundle as a private Kaggle dataset and run the notebook on GPU T4 x2.
# Needs KAGGLE_API_TOKEN (and KAGGLE_USERNAME) in the environment.
#
#   scripts/kaggle_run.sh dist/kaggle_bundle
set -euo pipefail

BUNDLE=$1
USER_NAME=${KAGGLE_USERNAME:?set KAGGLE_USERNAME}
KAGGLE=${KAGGLE:-kaggle}
DATASET="$USER_NAME/hinglish-toolbench-bundle"
KERNEL_DIR=dist/kaggle_kernel

cat > "$BUNDLE/dataset-metadata.json" <<JSON
{"title": "hinglish-toolbench-bundle", "id": "$DATASET", "licenses": [{"name": "CC-BY-4.0"}]}
JSON
# run from inside the folder: the CLI mishandles folder paths with slashes on Windows
if $KAGGLE datasets status "$DATASET" > /dev/null 2>&1; then
    (cd "$BUNDLE" && $KAGGLE datasets version -p . -m "update" -q)
else
    (cd "$BUNDLE" && $KAGGLE datasets create -p . -q)
fi
until [ "$($KAGGLE datasets status "$DATASET" 2>/dev/null)" = "ready" ]; do sleep 10; done

rm -rf "$KERNEL_DIR" && mkdir -p "$KERNEL_DIR"
cp training/kaggle_finetune.ipynb "$KERNEL_DIR/"
cat > "$KERNEL_DIR/kernel-metadata.json" <<JSON
{"id": "$USER_NAME/hinglish-toolbench-finetune", "title": "hinglish-toolbench-finetune",
 "code_file": "kaggle_finetune.ipynb", "language": "python", "kernel_type": "notebook",
 "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
 "dataset_sources": ["$DATASET"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
JSON
(cd "$KERNEL_DIR" && $KAGGLE kernels push -p . --accelerator NvidiaTeslaT4)
echo "running: https://www.kaggle.com/code/$USER_NAME/hinglish-toolbench-finetune"
echo "status:  $KAGGLE kernels status $USER_NAME/hinglish-toolbench-finetune"
echo "results: $KAGGLE kernels output $USER_NAME/hinglish-toolbench-finetune -p kaggle_out"
