"""Convert outside datasets into chat-format training data and an external test.

    python scripts/prepare_external.py --xlam PATH/xlam_function_calling_60k.json \
        --top-train PATH/hinglish-top/train.tsv --hfc PATH/hinglish-fc-test --out data/external

Sources (all free): xLAM function-calling-60k (Salesforce, CC-BY-4.0), Hinglish-TOP
(Google Research, Apache-2.0; train split only) and Hinglish-FC (Vashistha 2026,
Apache-2.0 / CC-BY-4.0; its tool definitions and its test set).
"""

import argparse
import csv
import json
from pathlib import Path

from htb.external import hfc_to_eval, top_to_sft, xlam_to_sft
from htb.io import write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlam", required=True)
    ap.add_argument("--top-train", required=True)
    ap.add_argument("--hfc", required=True, help="folder with test.jsonl and tools/top_tools.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--xlam-calls", type=int, default=500)
    ap.add_argument("--xlam-none", type=int, default=100)
    ap.add_argument("--top-n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    xlam_rows = json.loads(Path(args.xlam).read_text(encoding="utf-8"))
    xlam = xlam_to_sft(xlam_rows, args.xlam_calls, args.xlam_none, seed=args.seed)
    print("xlam:", write_jsonl(out / "xlam_train.jsonl", xlam))

    with open(args.top_train, encoding="utf-8") as f:
        top_rows = list(csv.DictReader(f, delimiter="\t"))
    tools = json.loads((Path(args.hfc) / "tools" / "top_tools.json").read_text(encoding="utf-8"))
    top, skipped = top_to_sft(top_rows, tools, args.top_n, seed=args.seed)
    print("hinglish-top train:", write_jsonl(out / "top_train.jsonl", top), "skipped:", dict(skipped))

    hfc_rows = [json.loads(line) for line in
                (Path(args.hfc) / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    print("hinglish-fc test:", write_jsonl(out / "hfc_test.jsonl", hfc_to_eval(hfc_rows)))


if __name__ == "__main__":
    main()
