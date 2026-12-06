"""Publish a model version to the Hugging Face Hub: GGUF files, the LoRA adapter, the card.

    python scripts/publish_model.py --repo <user>/hinglish-toolbench-qwen3-1.7b-GGUF \
        --card deploy/model_cards/qwen3-1.7b.md --gguf <file>.gguf [--gguf ...] \
        --lora <adapter dir> --version v3 [--private | --public]
        [--add browser/wllama-4.0.0/prefix-state.bin=<file>]

Each publish is one commit; --version also tags it, so earlier versions stay downloadable
(``revision="v1"``). The registry (reports/registry.json) records the files' sha256.
Needs HF_TOKEN with write access.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

LORA_FILES = ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
              "tokenizer_config.json", "chat_template.jinja")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--card", required=True, help="model card (README.md of the repo)")
    ap.add_argument("--gguf", action="append", default=[])
    ap.add_argument("--lora", help="LoRA adapter folder, uploaded to lora/")
    ap.add_argument("--add", action="append", default=[], metavar="PATH_IN_REPO=FILE",
                    help="any other file, e.g. the browser demo's saved prompt state")
    ap.add_argument("--version", help="tag for this commit, e.g. v3")
    ap.add_argument("--message", help="commit message (default: Release <version>)")
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument("--private", action="store_true", help="create as private")
    vis.add_argument("--public", action="store_true", help="make the repo public")
    args = ap.parse_args()

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    ops = [CommitOperationAdd("README.md", args.card)]
    ops += [CommitOperationAdd(Path(p).name, p) for p in args.gguf]
    if args.lora:
        ops += [CommitOperationAdd(f"lora/{name}", str(Path(args.lora) / name))
                for name in LORA_FILES if (Path(args.lora) / name).exists()]
    for spec in args.add:
        dest, _, src = spec.partition("=")
        ops.append(CommitOperationAdd(dest, src))
    info = api.create_commit(args.repo, operations=ops,
                             commit_message=args.message or (f"Release {args.version}" if args.version else "Update"))
    print("committed", info.commit_url)
    if args.version:
        api.create_tag(args.repo, tag=args.version, revision=info.oid, exist_ok=True)
        print("tagged", args.version)
    if args.public:
        api.update_repo_settings(args.repo, private=False)
        print("now public")
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
