"""Deploy the demo to a Hugging Face Docker Space.

    python scripts/deploy_space.py --space <user>/hinglish-toolbench \
        --model-hf <user>/hinglish-toolbench-qwen3-1.7b-GGUF:Q4_K_M --model-name qwen3-1.7b-lora

The Space gets deploy/Dockerfile, deploy/start.sh, the package source and the Space card
(deploy/space/README.md). It builds the image itself and downloads the GGUF on first start.
The model is chosen with Space variables, so switching models needs no rebuild of this script.
Needs HF_TOKEN with write access. Used by hand and by .github/workflows/deploy-space.yml.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def space_files() -> dict[str, Path]:
    """Path in the Space repo -> local file."""
    files = {
        "Dockerfile": ROOT / "deploy" / "Dockerfile",
        "deploy/start.sh": ROOT / "deploy" / "start.sh",
        "README.md": ROOT / "deploy" / "space" / "README.md",
        "pyproject.toml": ROOT / "pyproject.toml",
        "LICENSE": ROOT / "LICENSE",
    }
    for path in sorted((ROOT / "src").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".html"}:
            files[path.relative_to(ROOT).as_posix()] = path
    return files


def git_revision() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="Space repo id, e.g. user/hinglish-toolbench")
    ap.add_argument("--model-hf", help="GGUF to serve, as repo[:quant] (sets the MODEL_HF variable)")
    ap.add_argument("--model-name", help="name shown in the demo (sets MODEL_NAME)")
    ap.add_argument("--private", action="store_true", help="create the Space as private")
    ap.add_argument("--dry-run", action="store_true", help="list the files and stop")
    args = ap.parse_args()

    files = space_files()
    if args.dry_run:
        print("\n".join(f"{dst} <- {src.relative_to(ROOT)}" for dst, src in files.items()))
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private,
                    exist_ok=True)
    if args.model_hf:
        api.add_space_variable(args.space, "MODEL_HF", args.model_hf)
    if args.model_name:
        api.add_space_variable(args.space, "MODEL_NAME", args.model_name)

    existing = set(api.list_repo_files(args.space, repo_type="space"))
    ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for dst, src in files.items()]
    ops += [CommitOperationDelete(path_in_repo=f) for f in sorted(existing - set(files))
            if f.startswith("src/")]  # source files removed from the package
    rev = git_revision()
    info = api.create_commit(args.space, repo_type="space", operations=ops,
                             commit_message=f"Deploy {rev}")
    print(f"deployed {rev} ({len(ops)} operations): {info.commit_url}")
    print(f"app: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
