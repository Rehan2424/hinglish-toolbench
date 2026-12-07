"""Build, test locally, and deploy the in-browser demo (a static Hugging Face Space).

    python scripts/build_web.py                       # build into dist/web
    python scripts/build_web.py --serve --models-dir <folder with the GGUFs>
        # local server with the cross-origin isolation headers; open
        # http://localhost:8765/?model_url=/models/<file>.gguf  (add &test=1 for the self-test)
    python scripts/build_web.py --deploy <user>/<space> [--private]

Two files make the first visit faster, both produced by the page itself on the local server:
- ?export_state=1 saves the processed instructions (the KV cache of the fixed prompt) next to
  the GGUFs; upload it to the model repo as models.json's state_file. A CPU then downloads
  ~190 MB instead of spending minutes reading the instructions.
- ?test=1 runs the example requests; --record-examples dist/web/test_results.json keeps the
  answers as web/examples.json, shown for the example chips before the model is loaded.

The site is web/ (page, script, styles), wllama (llama.cpp in WebAssembly, pinned and
checked against the npm registry's hash), and this package as a wheel, which the page
runs in Pyodide. The model files are downloaded by the visitor's browser from the Hub.
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WLLAMA_VERSION = "4.0.0"
PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
REPO_URL = "https://github.com/Rehan2424/hinglish-toolbench"

SPACE_CARD = """\
---
title: Hinglish ToolBench (in-browser)
emoji: 🛺
colorFrom: yellow
colorTo: green
sdk: static
pinned: false
license: mit
short_description: Hinglish requests to app actions, in your browser
models:
  - Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF
datasets:
  - Rehan2424/hinglish-toolbench
tags:
  - hinglish
  - tool-calling
  - webassembly
  - on-device
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Hinglish ToolBench: in-browser demo

A fine-tuned Qwen3 model turns Hinglish, Hindi and Indian-English requests into calls to 17 app
tools. Everything runs in the visitor's browser: the model in llama.cpp compiled to WebAssembly
([wllama](https://github.com/ngxson/wllama)), and the prompt, schema validation and mock tools in
Python via [Pyodide](https://pyodide.org), from the same package as the benchmark. Nothing typed
in the demo leaves the device.

Code, data pipeline, benchmark and results: <{repo}>

Dataset: <https://huggingface.co/datasets/Rehan2424/hinglish-toolbench>

Built by `scripts/build_web.py` from `web/` in the repository.
"""


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def wllama_files(cache: Path) -> dict[str, bytes]:
    """The pinned wllama release from npm, checked against the registry's sha512."""
    meta = json.loads(fetch(f"https://registry.npmjs.org/@wllama/wllama/{WLLAMA_VERSION}"))
    tgz = cache / f"wllama-{WLLAMA_VERSION}.tgz"
    if not tgz.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tgz.write_bytes(fetch(meta["dist"]["tarball"]))
    algo, want = meta["dist"]["integrity"].split("-", 1)
    got = base64.b64encode(hashlib.new(algo, tgz.read_bytes()).digest()).decode()
    if got != want:
        tgz.unlink()
        raise SystemExit(f"wllama {WLLAMA_VERSION}: hash mismatch, download removed")
    wanted = {"package/esm/index.js": "index.js", "package/esm/wasm/wllama.wasm": "wllama.wasm",
              "package/LICENCE": "LICENCE"}
    out = {}
    with tarfile.open(tgz) as tar:
        for member, name in wanted.items():
            out[name] = tar.extractfile(member).read()
    return out


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():  # empty it, but keep the folder (a local server may be serving it)
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    (out / "wllama").mkdir()
    for name in ("index.html", "app.js", "style.css", "examples.json"):
        if (ROOT / "web" / name).exists():
            shutil.copy(ROOT / "web" / name, out / name)
    for name, data in wllama_files(ROOT / "dist" / ".cache").items():
        (out / "wllama" / name).write_bytes(data)

    subprocess.run([sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps", "-q",
                    "-w", str(out / "py")], check=True)
    wheel = next((out / "py").glob("*.whl")).name

    models = json.loads((ROOT / "web" / "models.json").read_text(encoding="utf-8"))
    for m in models["models"]:
        m["url"] = f"https://huggingface.co/{m['repo']}/resolve/main/{m['file']}"
        if m.get("state_file"):  # the processed instructions, valid for one wllama version
            m["state_url"] = (f"https://huggingface.co/{m['repo']}/resolve/main/"
                              + m["state_file"].format(wllama=WLLAMA_VERSION))
    config = {"pyodide": PYODIDE, "wheel": f"py/{wheel}", "repo": REPO_URL,
              "default": models["default"], "models": models["models"]}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8", newline="\n")
    (out / "README.md").write_text(SPACE_CARD.format(repo=REPO_URL), encoding="utf-8", newline="\n")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"built {out} ({size / 1e6:.1f} MB): wllama {WLLAMA_VERSION}, {wheel}")


def record_examples(results: Path) -> None:
    """Turn a self-test run (?test=1) into web/examples.json: the answers the page shows for
    the example chips before the model is loaded. Every answer is the model's own output."""
    run = json.loads(results.read_text(encoding="utf-8"))
    if not run.get("ok"):
        raise SystemExit(f"{results}: the self-test failed: {run.get('error', '')[:300]}")
    t = run["timings"]
    browser = "Chrome" if "Chrome/" in run.get("user_agent", "") else "a browser"
    device = f"{browser}, {'GPU' if t.get('gpu') else 'CPU'}, {t.get('threads')} threads"
    examples = {"model": run["model"], "wllama": WLLAMA_VERSION, "device": device,
                "answers": {c["text"]: {"now": c["now"], "result": c["result"]} for c in run["cases"]}}
    target = ROOT / "web" / "examples.json"
    target.write_text(json.dumps(examples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {target}: {len(examples['answers'])} answers from {run['model']} ({device})")


class Handler(http.server.SimpleHTTPRequestHandler):
    """Static files with the cross-origin isolation headers (needed for multi-threaded
    WebAssembly), byte ranges (wllama downloads big files in parts), local GGUFs under
    /models/, and POST /__test_results for the headless self-test."""

    models_dir: Path | None = None
    results_path: Path | None = None

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def translate_path(self, path: str) -> str:
        if self.models_dir and path.split("?")[0].startswith("/models/"):
            return str(self.models_dir / Path(path.split("?")[0]).name)
        return super().translate_path(path)

    def do_POST(self) -> None:  # noqa: N802
        route = self.path.split("?")[0]
        if route not in ("/__test_results", "/__state") or not self.results_path:
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if route == "/__state":  # next to the GGUFs (served under /models/), kept across builds
            model = self.path.partition("model=")[2] or "model"
            target = (self.models_dir or ROOT / "dist") / f"prefix-state-{model}-wllama-{WLLAMA_VERSION}.bin"
        else:
            target = self.results_path
        target.write_bytes(body)
        self.send_response(204)
        self.end_headers()
        print(f"written {target} ({len(body) / 1e6:.1f} MB)", flush=True)

    def send_head(self):  # noqa: ANN201
        rng = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if not rng or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        start_s, _, end_s = rng.replace("bytes=", "").partition("-")
        start = int(start_s) if start_s else max(0, size - int(end_s))
        end = min(int(end_s), size - 1) if end_s and start_s else size - 1
        f = open(path, "rb")  # noqa: SIM115 (closed by the caller, as in the base class)
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        return io.BufferedReader(_Limited(f, end - start + 1))


class _Limited(io.RawIOBase):
    """A file object that stops after ``n`` bytes (the end of a requested range)."""

    def __init__(self, f, n: int) -> None:  # noqa: ANN001
        self.f, self.left = f, n

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:  # noqa: ANN001
        if self.left <= 0:
            return 0
        data = self.f.read(min(len(b), self.left))
        b[: len(data)] = data
        self.left -= len(data)
        return len(data)

    def close(self) -> None:
        self.f.close()
        super().close()


def serve(out: Path, port: int, models_dir: Path | None) -> None:
    Handler.models_dir = models_dir
    Handler.results_path = out / "test_results.json"
    Handler.extensions_map = {**Handler.extensions_map, ".js": "text/javascript",
                              ".mjs": "text/javascript", ".wasm": "application/wasm"}
    handler = functools.partial(Handler, directory=str(out))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"serving {out} on http://localhost:{port}", flush=True)
        httpd.serve_forever()


def deploy(out: Path, space: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip() or "unknown"
    info = api.upload_folder(repo_id=space, repo_type="space", folder_path=str(out),
                             ignore_patterns=["test_results.json"], delete_patterns=["*"],
                             commit_message=f"Deploy {rev}")
    print(f"deployed {rev}: {info.commit_url}")
    host = space.lower().replace("/", "-").replace("_", "-").replace(".", "-")
    print(f"app: https://{host}.static.hf.space  (page: https://huggingface.co/spaces/{space})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "dist" / "web"))
    ap.add_argument("--no-build", action="store_true", help="use the existing build")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--models-dir", help="serve the GGUFs in this folder under /models/")
    ap.add_argument("--deploy", metavar="SPACE", help="upload to this static Space")
    ap.add_argument("--private", action="store_true", help="create the Space as private")
    ap.add_argument("--record-examples", metavar="RESULTS",
                    help="save a self-test run's answers as web/examples.json (before building)")
    args = ap.parse_args()

    if args.record_examples:
        record_examples(Path(args.record_examples))
    out = Path(args.out).resolve()
    if not args.no_build:
        build(out)
    if args.deploy:
        deploy(out, args.deploy, args.private)
    if args.serve:
        serve(out, args.port, Path(args.models_dir).resolve() if args.models_dir else None)


if __name__ == "__main__":
    main()
