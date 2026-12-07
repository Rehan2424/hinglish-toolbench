"""Build the dataset release (and optionally upload it to the Hugging Face Hub).

    python scripts/release_dataset.py [--out dist/hf_dataset]
    python scripts/release_dataset.py --repo <user>/hinglish-toolbench [--private | --public]

Layout of the release folder:

    README.md            dataset card (docs/dataset_card.md)
    tools.json           JSON schemas of the 17 tools
    data/<split>.jsonl   flat rows for the Hub viewer and `datasets`: tool calls and meta are
                         JSON strings, because their shape differs from tool to tool
    native/<split>.jsonl the repository's own format (htb.schema.Example), read by `htb eval`

Script tags of train and dev are re-derived with the rule already applied to the test set
(scripts/retag_script.py). Only synthetic data is released; real users' messages
(data/real/) never are.
Needs HF_TOKEN with write access for --repo.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from retag_script import tag as script_tag  # noqa: E402

from htb.io import read_jsonl  # noqa: E402
from htb.schema import Example  # noqa: E402
from htb.tools import TOOLS  # noqa: E402

SPLITS = {"train": "data/splits_v3/train.jsonl", "validation": "data/splits_v3/dev.jsonl", "test": "data/test.jsonl"}


def flat(ex: Example) -> dict:
    return {
        "id": ex.id,
        "category": ex.category,
        "script": ex.script,
        "now": ex.context.now,
        "city": ex.context.city,
        "messages": [m.model_dump() for m in ex.messages],
        "action": ex.expected.action,
        "tool_calls": json.dumps([c.model_dump() for c in ex.expected.tool_calls], ensure_ascii=False),
        "style_imitation": bool(ex.meta.get("imitated")),
        "human_reviewed": bool(ex.meta.get("human_reviewed")),
        "meta": json.dumps(ex.meta, ensure_ascii=False),
    }


def retag(row: dict) -> dict:
    new = script_tag(row)
    if new != row["script"]:
        row = {**row, "script": new, "meta": {**row.get("meta", {}), "script_retagged": f"{row['script']}->{new}"}}
    return row


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build(out: Path, card: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    seen: set[str] = set()
    for split, src in SPLITS.items():
        exs = [Example.model_validate(retag(r)) for r in read_jsonl(ROOT / src)]
        ids = {e.id for e in exs}
        assert len(ids) == len(exs), f"duplicate ids in {split}"
        assert not ids & seen, f"{split} shares ids with another split"
        assert not any(e.id.startswith("real") or e.meta.get("source") == "real" for e in exs), "real data"
        seen |= ids
        name = "dev" if split == "validation" else split
        write_jsonl(out / "data" / f"{name}.jsonl", (flat(e) for e in exs))
        write_jsonl(out / "native" / f"{name}.jsonl", (e.model_dump() for e in exs))
        cats = Counter(e.category for e in exs)
        scripts = Counter(e.script for e in exs)
        style = sum(bool(e.meta.get("imitated")) for e in exs)
        print(f"{split}: {len(exs)}  categories {dict(cats)}  scripts {dict(scripts)}  style-imitation {style}")
    (out / "tools.json").write_text(
        json.dumps([t.json_schema() for t in TOOLS.values()], ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    shutil.copyfile(card, out / "README.md")
    print("built", out)


def upload(out: Path, repo: str, private: bool, public: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    info = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out),
                             commit_message="Release v1: reviewed test set, train and dev")
    print("committed", info.commit_url if hasattr(info, "commit_url") else info)
    if public:
        api.update_repo_settings(repo, repo_type="dataset", private=False)
        print("now public")
    print(f"https://huggingface.co/datasets/{repo}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dist" / "hf_dataset"))
    ap.add_argument("--card", default=str(ROOT / "docs" / "dataset_card.md"))
    ap.add_argument("--repo", help="upload to this dataset repo after building")
    vis = ap.add_mutually_exclusive_group()
    vis.add_argument("--private", action="store_true", help="create as private")
    vis.add_argument("--public", action="store_true", help="make the repo public")
    args = ap.parse_args()
    out = Path(args.out)
    build(out, Path(args.card))
    if args.repo:
        upload(out, args.repo, args.private, args.public)


if __name__ == "__main__":
    main()
