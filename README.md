# Hinglish ToolBench

**Can a 1B-parameter model, running offline on a laptop CPU, turn Hinglish requests into correct API calls?**

Most Indian users don't type in clean English. They write things like:

> kal subah 7 baje ke baad Delhi se Jaipur ki train dikhao, 3AC chahiye

An assistant has to turn that into a structured call:

```json
{"name": "search_trains",
 "arguments": {"source": "Delhi", "destination": "Jaipur", "date": "2026-11-27",
               "travel_class": "3A", "depart_after": "07:00"}}
```

Large hosted models do this reasonably well, but they are expensive per request, need a network connection, and send user data to a third party. Small open models are cheap and private, but they struggle with code-mixed input: *kal* means tomorrow or yesterday depending on context, *saade 7* is 7:30, *dedh hazaar* is 1,500, and the same sentence can arrive in Latin or Devanagari script.

This project has three parts:

1. **A benchmark** for Hinglish tool calling: 17 tools across banking, travel, food, productivity and utilities; five task types; a test set of 703 examples [human-verified: pending].
2. **A label-first synthetic data pipeline** that produces training data with correct-by-construction labels.
3. **A distilled small model**, fine-tuned with LoRA and quantized for CPU inference, compared against hosted APIs on accuracy, latency and cost.

> **Status:** benchmark design, data pipeline and evaluation harness are complete and tested. Data generation, fine-tuning and results are in progress (see [Roadmap](#roadmap)).

---

## Task

The model receives a system prompt (current date and time, the user's city, tool schemas) and a conversation. It must reply with one JSON object:

| action | when | example |
| --- | --- | --- |
| `call` | the request maps to one or more tools | *"balance batao aur Priya ko 500 bhej do"* → two calls |
| `clarify` | a required argument is missing | *"Amit ko paise bhejne hain"* → ask how much |
| `respond` | no tool fits | *"Goa mein hotel book kar do"* → there is no hotel tool |

Examples come in five categories: `single`, `parallel` (several calls in one message), `multi_turn` (the missing detail arrives after a follow-up question), `clarify`, and `irrelevant`. Irrelevant requests include *hard negatives* that sound like a supported tool but are not, such as cancelling a flight when only flight search exists.

Inputs come in three scripts: romanized Hinglish, Devanagari, and Indian English.

## Data pipeline

```mermaid
flowchart LR
    A[Sample a valid call in code<br/>+ Hinglish phrasing hints] --> B[Teacher LLM writes<br/>the user message]
    B --> C[Lint: script, leaks,<br/>ids present]
    C --> D[Round-trip check:<br/>second model recovers<br/>the label blind]
    D -->|match| E[(train / dev)]
    D -->|mismatch| F[(rejects, for analysis)]
    E --> G[Test candidates<br/>flagged + 10% audit<br/>checked by hand]
```

**Label first, text second.** Most synthetic tool-calling datasets ask an LLM to write a request and its label together, so label errors are baked in. Here the call is sampled in code from typed tool definitions, so every label is valid by construction. The teacher model only writes the user's message, following phrasing hints such as `Date: "parso"` or `Amount: "dedh hazaar"`.

**Round-trip verification.** A different model that never sees the label must recover it from the message alone. If it can't, the message is ambiguous or unfaithful, and the example is dropped.

**Accept if any verifier agrees.** A single verifier rejects not only bad messages but also good ones it simply misreads. In the pilot, a strong hosted model read *"shaam saade 4 baje"* as 16:00 and *"agle hafte Tuesday"* as the wrong date. Filtering on one verifier would quietly strip exactly the hard Hinglish cases the benchmark exists to test. So verifiers are tried in order, and an example is kept as soon as one recovers the label. Examples that every verifier rejects are kept, with all outputs attached, and always sent to human review for the test set.

**Hinglish coverage by design.** The sampler controls which surface forms appear, so the data reliably covers the hard cases:

| phenomenon | examples |
| --- | --- |
| relative dates | *aaj, kal, parso, is Friday, shukravaar ko, agle hafte Monday* |
| *kal* ambiguity | tomorrow for plans, yesterday for past transactions |
| spoken times | *shaam saade 7* (19:30), *sava 8* (8:15), *paune 9* (8:45), *dopahar dedh baje* (13:30) |
| spoken amounts | *dedh hazaar* (1,500), *dhai sau* (250), *ek lakh*, *2k*, *₹15,00,000* |
| implicit context | *"yahan ka mausam"* → user's city; no departure city → user's city |
| aliases | *Bombay, Dilli, Banaras, Gurgaon*, Devanagari city names |
| next occurrence | *"roz subah 8 baje"* at 10:00 → tomorrow 08:00, daily |

Coverage needs more than variety: a uniform spread of dates over a month makes *kal* and *parso* rare, even though they are the most common forms and the most ambiguous. So the sampler weights dates toward the near term (55% within two days) and amounts toward their spoken forms. Measured on the phrasing hints, this gives 4.5× more *kal* and 6× more *parso* than uniform sampling.

**Outside data, all free.** Training also mixes in two outside datasets, kept to under half of the mix:

- human-written Hinglish requests from the **train** split of [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) (Apache-2.0), converted to tool calls whose arguments are the user's exact words, with the tool definitions published by Hinglish-FC;
- English examples from [xLAM function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (CC-BY-4.0), which use thousands of different tools.

Each training example shows a shuffled subset of tools, so the model learns to read the tool list instead of memorising one. A prompt rule tells it to follow a parameter's own description (such as "copy the user's exact words") over the defaults. Training also adds chat-style spelling noise (*nahi → nhi*, *please → plz*) to part of the data. The noise never touches numbers, names, dates, times or amounts (`htb noisify`), so labels stay valid.

**External test.** The [Hinglish-FC](https://huggingface.co/datasets/MukulVashistha/hinglish-fc-test) test set is scored in its own conventions (`htb eval-external`). Its 300 human-written turns come from the Hinglish-TOP **test** split, which is never trained on. Our converter reproduces 278 of its 279 published tool-call labels exactly.

## Evaluation

The headline metric is **task accuracy**: an example counts as solved only if the action is right and, for calls, the set of calls matches exactly. Order doesn't matter, and arguments equal to their defaults are ignored. Diagnostics break failures down further:

| metric | what it catches |
| --- | --- |
| parse rate | output is not usable JSON |
| schema-valid rate | wrong types, unknown keys, bad date formats (strict validation) |
| hallucination rate | calls to tools that don't exist |
| tool selection accuracy | right intent, regardless of arguments |
| argument precision / recall / F1 | partial credit at the slot level |
| false-call rate | calling a tool when it should clarify or decline |

Each argument is compared according to a policy declared in its tool definition:

- **exact** for enums, numbers, dates and ids.
- **entity** for cities and people, ignoring case and resolving aliases, so *Bombay* = *Mumbai* = *मुंबई*.
- **fuzzy** for free text: F1 over content words with function words removed, so *"Call mummy"* matches *"Mummy ko call"* but not *"Call papa"*. Each free-text label also accepts a short list of paraphrases plus the user's own phrasing (*"dinner split"* = *"dinner share"* = *"dinner ka hissa"*), similar to how BFCL allows multiple ground truths.

Results are reported overall, by category, by script, and **by Hinglish phenomenon**: *kal*, *parso*, weekday references, *saade/sava/paune* times, spoken amounts, colloquial city names, and implicit cities. Phenomena are detected from the message text itself (`src/htb/eval/phenomena.py`), so the slices also work on hand-edited or external data. Task accuracy comes with a 95% bootstrap confidence interval.

## Results

*Coming soon:* hosted API baselines, zero-shot and few-shot small models, and the fine-tuned model (full precision and 4-bit), with CPU latency and cost per 1,000 requests.

## Limitations

- The messages are synthetic: an LLM wrote them from controlled hints. They cover the targeted Hinglish phenomena reliably, but are cleaner than real chat or speech-to-text input.
- Every example passed a round-trip check by one of the verifier models (Gemma 4 31B, gpt-oss-120b, Qwen3.8-27B), so those models are flagged as optimistic in the results. Test candidates that all verifiers rejected were still hand-reviewed, which reduces this bias.
- One annotator reviewed the test set [human-verified: pending]. Examples the primary verifier confirmed and that fell outside the random audit rely on that verification; the audit measures its error rate [audit error rate: pending].

More detail is in the [datasheet](docs/DATASHEET.md).

## Related work

- **Tool-calling benchmarks.** [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) set the standard categories (simple, parallel, relevance, irrelevance) that this benchmark follows. [BFCL-Hi](https://arxiv.org/abs/2508.19831) and [MLCL](https://arxiv.org/abs/2601.05366) translate BFCL queries into Hindi and other languages. Both use formal, translated Hindi with generic tools. This benchmark targets what Indian users actually type: romanized, code-mixed Hinglish, India-specific services (UPI, PNR, 3AC), and spoken forms of dates, times and amounts.
- **Hinglish tool calling.** The closest work is [Hinglish-FC](https://huggingface.co/datasets/MukulVashistha/hinglish-fc-test) (Vashistha, 2026). It is a 674-turn test set: 300 human-written turns converted from [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset), plus template and AI-drafted business turns. It comes with a QLoRA-tuned Qwen3-1.7B. Its Hinglish-TOP arguments keep the user's exact words, it has 8 Devanagari turns, and its model rarely declines unsupported requests that resemble an offered tool (4/21). This benchmark complements it. Here relative dates, spoken times and amounts must be resolved to absolute values. Devanagari and Indian English each make up about a fifth of the data. Multi-turn clarification, parallel calls and near-miss requests to decline are included, and every result is sliced by Hinglish phenomenon.
- **Code-mixing and LLMs.** [CodeMixBench](https://arxiv.org/abs/2505.05063) finds that Hinglish prompts lower accuracy, most sharply for small models. [COMI-LINGUA](https://arxiv.org/abs/2503.21670) provides human-annotated Hinglish data for classic NLP tasks. Neither covers structured actions.
- **Small models for function calling.** [TinyAgent](https://arxiv.org/abs/2409.00608) and Google's [FunctionGemma](https://blog.google/technology/developers/functiongemma/) show that small fine-tuned models can handle tool calls on-device. [TinyLLM](https://arxiv.org/abs/2511.22138) finds 1–3B models clearly ahead of sub-1B ones. This project tests whether that holds for code-mixed input, at 0.6B and 1.7B parameters.
- **Synthetic data.** Most synthetic tool-calling sets (e.g. [APIGen](https://arxiv.org/abs/2406.18518)) have an LLM write the query and its label together, then filter the result. Here the label is fixed first in code, and the LLM writes only the query. Filtering checks whether an independent model can recover that label.

## Quickstart

```bash
pip install -e ".[dev]"
pytest

htb tools                                   # print the 17 tool schemas
htb scenarios --n 5000 --seed 0 --out data/scenarios.jsonl
htb eval --examples data/seed/examples.jsonl --oracle   # sanity check: 100%
```

Generation and verification work with any OpenAI-compatible endpoint: Gemini, Groq, OpenRouter, OpenAI, or a local llama.cpp, vLLM or Ollama server. Put keys in `.env` (see `.env.example`):

```bash
# one pool: sample -> phrase -> lint -> verify (resumable; see the script for models)
scripts/build_pool.sh train_a 3000 11 a

# or stage by stage
htb generate --scenarios data/scenarios.jsonl --out data/generated.jsonl \
    --rejects data/rejects_gen.jsonl --provider gemini --model gemini-3.5-flash-lite --rpm 12
htb verify --examples data/generated.jsonl --out data/verified.jsonl \
    --rejects data/rejects_verify.jsonl --provider gemini --model gemma-4-31b-it \
    --fallback groq:openai/gpt-oss-120b --fallback groq:qwen/qwen3.8-27b
```

Every stage is resumable. Rerunning a command skips examples it has already processed, and a provider's daily quota stops a run cleanly. On free tiers, the data is built over several days.

**Test set [human-verified: pending].** Candidates come from separate scenario seeds. Some candidates the primary verifier did not confirm: only a fallback agreed, no verifier agreed, or the script label was corrected. All of those are checked by hand, plus a blind random 10% audit of the ones it did confirm. Checking happens in an offline review page (keyboard-driven: accept, reject, or edit the label). The audit gives the error rate of the examples accepted without review [audit error rate: pending].

```bash
htb review --examples data/test_pool*/verified.jsonl data/test_pool*/rejects_verify.jsonl \
    --out data/review/test_review.html --audit-frac 0.1
htb apply-review --candidates data/review/test_review.candidates.jsonl --decisions review_decisions.json \
    --auto data/review/test_review.auto.jsonl --reviewer human --out data/test.jsonl
htb split --examples data/train_*/verified.jsonl --exclude data/test.jsonl --out-dir data/splits
```

### Baselines and evaluation

```bash
htb predict --examples data/test.jsonl --out preds/<name>.jsonl --provider <p> --model <m>
htb eval --examples data/test.jsonl --predictions preds/<name>.jsonl --report reports/<name>.json

# several models in one table, on the examples all of them answered
htb compare --examples data/test.jsonl --phenomena \
    --predictions qwen3-1.7b=preds/qwen3-1.7b.jsonl gpt-oss-20b=preds/gpt-oss-20b.jsonl
```

## Fine-tuning

`training/` holds a self-contained LoRA pipeline (transformers + peft). The loss is masked to the assistant's answer, and the LoRA weights stay in fp32, so fp16 training works on GPUs without bf16 (T4, P100). It fits a free 16 GB Kaggle or Colab GPU for models up to ~2B parameters.

```bash
scripts/make_kaggle_bundle.sh data/splits data/test.jsonl   # data + scripts -> dist/kaggle_bundle
# upload as a Kaggle dataset, then run training/kaggle_finetune.ipynb. For Qwen3-1.7B and 0.6B it runs
#   zero-shot predictions -> LoRA fine-tuning -> predictions with the adapter,
# then merges the 1.7B adapter and exports a 4-bit GGUF (Q4_K_M) for llama.cpp,
# and uploads adapters and GGUF files to the Hugging Face Hub if an HF_TOKEN secret is set
htb eval --examples data/test.jsonl --predictions preds/qwen3-1.7b-lora.jsonl
```

The notebook is generated by `training/build_notebook.py`.

## Serving

The model only *proposes* actions. Every call is validated against the tool schemas before anything runs, and invalid calls are reported, never executed. The demo runs valid calls against a mock backend that returns fake, deterministic data.

```bash
pip install -e ".[serve]"

# the small model on CPU, through llama.cpp's OpenAI-compatible server
llama-server -hf <user>/<repo>:Q4_K_M --port 8080 --jinja
htb serve --provider local --model qwen3-1.7b-lora \
    --extra '{"chat_template_kwargs": {"enable_thinking": false}}'
# or any hosted model
htb serve --provider groq --model openai/gpt-oss-20b
```

Open `http://localhost:8000` for the demo page, or call the API:

```bash
curl -s localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Priya ko dedh hazaar bhej do"}], "city": "Pune"}'
```

```json
{"action": "call", "ok": true, "latency_ms": 412.3,
 "tool_calls": [{"name": "transfer_money", "arguments": {"recipient": "Priya", "amount": 1500.0}, "valid": true}],
 "executions": [{"tool": "transfer_money", "summary": "Sent ₹1,500 to Priya via UPI. Ref UPI…"}]}
```

**MCP.** `htb mcp` exposes the model as an [MCP](https://modelcontextprotocol.io) server over stdio, with an `understand_request` tool and the tool schemas as a resource. An agent can then hand Hinglish requests to the small local model and get validated calls back.

**Docker.** `deploy/Dockerfile` bundles llama.cpp and the API in one CPU-only image, which can also run as a Hugging Face Docker Space.

## Repository layout

```text
src/htb/
  tools.py        17 tool definitions (pydantic): schema, strict validation, match policies
  prompting.py    the system prompt and output format, shared by every stage
  lexicon.py      cities, aliases, names, dishes, free-text paraphrases, out-of-scope requests
  splits.py       de-duplication, train/dev split, test-set review
  sft.py          chat-format export for fine-tuning
  gen/
    hinglish.py   spoken forms of dates, times, amounts and counts
    sampler.py    label-first scenario sampling for all five categories
    prompts.py    teacher prompt
    pipeline.py   generate -> lint -> verify, resumable and parallel
  eval/
    parse.py      robust JSON extraction from model output
    matching.py   per-field matching, call alignment
    metrics.py    scoring and reports
    phenomena.py  tags examples by Hinglish phenomenon for sliced results
  llm.py          OpenAI-compatible client with retries and rate limiting
  assistant.py    live inference: prompt, parse, validate
  server.py       FastAPI service and demo page (demo.html)
  mcp_server.py   MCP server
  mock_backend.py fake tool implementations for the demo
  cli.py          `htb` command
training/         LoRA fine-tuning, batched inference, Kaggle notebook
deploy/           CPU Docker image (llama.cpp + API)
scripts/          pool building, Kaggle bundle
data/seed/        hand-written examples (style references and test fixtures)
tests/            unit and pipeline tests
```

## Roadmap

- [x] Tool definitions, strict validation, matching policies
- [x] Label-first scenario sampler with Hinglish surface forms
- [x] Generation, lint and round-trip verification pipeline
- [x] Evaluation harness and reports
- [x] Pilot run and fixes (script compliance, verifier disagreement, free-text scoring)
- [x] Test-set review tooling, splits, chat export
- [x] LoRA training and inference pipeline (smoke-tested end to end)
- [ ] Generate and verify the training set (in progress)
- [ ] Test set review [human-verified: pending]; publish the dataset with a datasheet
- [ ] Hosted API and zero-shot baselines
- [ ] LoRA fine-tuning of 0.6B and 1.7B models (ablations: data size, filtering, script, prompt format)
- [ ] 4-bit quantization, CPU latency benchmark, cost comparison
- [x] FastAPI service, demo page, MCP server
- [ ] Docker image with the fine-tuned model, live demo on Hugging Face Spaces

## License

Code is MIT-licensed. The dataset will be released under CC BY 4.0.

Outside data: Hinglish-TOP (Agarwal et al., 2023; Google Research, Apache-2.0), xLAM function-calling-60k (Liu et al., 2024; Salesforce, CC-BY-4.0) and Hinglish-FC (Vashistha, 2026; Apache-2.0 / CC-BY-4.0).
