# Hinglish ToolBench

[![CI](https://github.com/Rehan2424/hinglish-toolbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Rehan2424/hinglish-toolbench/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-runs_in_your_browser-yellow)](https://huggingface.co/spaces/Rehan2424/hinglish-toolbench)
[![Model](https://img.shields.io/badge/model-Hugging_Face-orange)](https://huggingface.co/Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**Can a 1.7B-parameter model, running offline on a laptop CPU, turn Hinglish requests into correct API calls?**

Most Indian users don't type in clean English. They write things like:

> kal subah 7 baje ke baad Delhi se Jaipur ki train dikhao, 3AC chahiye

An assistant has to turn that into a structured call:

```json
{"name": "search_trains",
 "arguments": {"source": "Delhi", "destination": "Jaipur", "date": "2026-11-27",
               "travel_class": "3A", "depart_after": "07:00"}}
```

Large hosted models do this reasonably well, but they are expensive per request, need a network connection, and send user data to a third party. Small open models are cheap and private, but they struggle with code-mixed input: *kal* means tomorrow or yesterday depending on context, *saade 7* is 7:30, *dedh hazaar* is 1,500, and the same sentence can arrive in Latin or Devanagari script.

This project has four parts:

1. **A benchmark** for Hinglish tool calling: 17 tools across banking, travel, food, productivity and utilities; five task types; a test set of 703 examples, hand-checked wherever the automatic verification was unsure, plus a random audit.
2. **A label-first synthetic data pipeline** that produces training data with correct-by-construction labels.
3. **A distilled small model**, fine-tuned with LoRA and quantized for CPU inference, compared against hosted APIs on accuracy, latency and cost.
4. **Deployment and operations:** a model that runs offline on a laptop CPU and inside a browser tab, an HTTP API with metrics, an MCP server, and a release process (data versioning, a statistical release gate, a model registry, CI/CD).

| | Qwen3-1.7B + LoRA (v3, this project) | Gemma 4 26B (hosted) |
|---|---|---|
| Benchmark test set (703) | 78.8 | 80.2 |
| Real users' messages (68, typos included) | 54.4 | 50.0 |
| Calls a tool when it should ask or decline | 3.0% | 7.1% |
| Size and where it runs | 1.7B: a laptop CPU, or your browser | 26B: Google's servers |

**The answer is yes, within the margin of error:** none of the three differences is statistically significant (exact McNemar p = 0.49, 0.72 and 0.12): on these tests, a model 15 times smaller, running on the user's own device, is on par with the hosted one. Neither is good enough on real messages yet: both get only about half right.

**Try it:** [in-browser demo](https://huggingface.co/spaces/Rehan2424/hinglish-toolbench) (the model runs on your device: a 1.8 GB download, best on a laptop or desktop) · **Model:** [GGUF + LoRA on Hugging Face](https://huggingface.co/Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF) · **Dataset:** [train, dev and test on Hugging Face](https://huggingface.co/datasets/Rehan2424/hinglish-toolbench)

[![The in-browser demo: one Hinglish message becomes two validated tool calls, and the money transfer waits for the user's confirmation](docs/demo.png)](https://huggingface.co/spaces/Rehan2424/hinglish-toolbench)

> **Status:** benchmark, data pipeline, three model versions, serving and release tooling are complete. The current release (v3) adds training data written in a real user's typing style: +5.3 points on the test set over v1 and +13.2 on real users' messages, both significant ([Results](#results)). The test set and the real-user labels have been reviewed by hand, and the [dataset](https://huggingface.co/datasets/Rehan2424/hinglish-toolbench) is public.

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

All numbers are on the final 703-example test set, after the manual review ([how it was checked](docs/DATASHEET.md)). Task accuracy counts an example as correct only if the action, every tool name and every argument match. v1 is the first release; v3, the current release, adds training data in a real writer's typing style ([details](#v3-training-data-in-a-real-writers-typing-style)).

| Model | Size | Runs on | Task accuracy (95% CI) | Arg F1 | False calls | Latency p50 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, zero-shot | 0.6B | T4 GPU | 13.9 (11.5–16.5) | 27.6 | 75.0 | 0.9 s ᵃ |
| Qwen3-1.7B, zero-shot | 1.7B | T4 GPU | 29.0 (25.8–32.3) | 50.1 | 57.1 | 1.4 s ᵃ |
| Qwen3-0.6B + LoRA v1 | 0.6B | T4 GPU | 59.3 (55.5–63.0) | 74.7 | 26.2 | 1.0 s ᵃ |
| Qwen3-1.7B + LoRA v1 | 1.7B | T4 GPU | 73.5 (70.3–76.7) | 84.3 | 13.7 | 1.3 s ᵃ |
| Qwen3-1.7B + LoRA v1, 8-bit GGUF (Q8_0) | 1.8 GB file | laptop CPU ᵇ | 73.3 (70.0–76.5) | 84.5 | 10.7 | 9.6 s |
| Qwen3-1.7B + LoRA v1, 4-bit GGUF (Q4_K_M) | 1.1 GB file | laptop CPU ᵇ | 69.6 (66.1–72.8) | 80.6 | 17.3 | 6.7 s |
| **Qwen3-0.6B + LoRA v3** | 0.6B | T4 GPU | 68.7 (65.3–72.1) | 80.2 | 8.3 | 1.0 s ᵃ |
| **Qwen3-1.7B + LoRA v3 (current release)** | 1.7B | T4 GPU | **78.8 (75.7–81.7)** | 88.2 | **3.0** | 1.3 s ᵃ |
| Gemma 4 26B | 26B | Google API | 80.2 (77.1–83.2) | 92.1 | 7.1 | 15.9 s ᶜ |

ᵃ Batched inference (8 per batch), time per example. ᵇ Intel i7-1065G7 (4 cores, 2019), llama.cpp, one request at a time. ᶜ Free tier, including network and queueing.
False calls: share of examples that should get a clarifying question or a plain reply where the model called a tool anyway.

**On a laptop CPU** (measured on v1), the 8-bit file keeps full accuracy (73.3 vs 73.5) and answers in 9.6 s at the median.
- **4-bit:** about 30% faster (6.7 s median, 10.8 s at the 90th percentile), but costs 4 points (69.6). Most of the changes are small: an optional argument dropped, a time off by 30 minutes.
- **Where the time goes (4-bit):** about 2 s is reading the request-specific end of the prompt, because llama.cpp caches the shared instructions and tool list. The other ~5 s is writing about 45 output tokens at ~10 tokens/s.
- **Which to use:** 8-bit when accuracy matters, 4-bit on low-memory devices.

On the 228 examples that every model, including the earlier llama.cpp baselines, answered (fine-tunes: v1):

| Model | Task accuracy (95% CI) |
|---|---|
| Qwen3-0.6B zero-shot (llama.cpp, Q8) | 15.8 (11.4–20.6) |
| Qwen3-1.7B zero-shot (llama.cpp, Q8) | 32.0 (26.3–38.2) |
| Qwen3-0.6B + LoRA | 65.8 (59.7–71.9) |
| gpt-oss-20b (Groq) | 68.9 (62.7–74.6) |
| **Qwen3-1.7B + LoRA** | **77.6 (72.4–82.9)** |
| Gemma 4 26B (Google API) | 80.3 (75.0–85.5) |

Gemma 4 and gpt-oss are siblings of two of the verifier models, so their scores may be optimistic (see [Limitations](#limitations)).

**What fine-tuning fixed, and what it did not** (measured on v1). Fine-tuning taught the output format and tool choice: 100% of outputs parse, the right tools are picked 95% of the time, and no tool is ever invented. What remains hard is resolving spoken dates and times. Of the 1.7B model's 186 errors, 69 are wrong only in a date or time argument.

| Phenomenon | n | 0.6B zero-shot | 0.6B + LoRA | 1.7B + LoRA | Gemma 4 26B |
|---|---|---|---|---|---|
| *kal* (tomorrow / yesterday) | 57 | 0.0 | 47.4 | 70.2 | 71.9 |
| *parso* (day after tomorrow) | 13 | 0.0 | 23.1 | 38.5 | 92.3 |
| weekday reference ("coming Friday") | 56 | 0.0 | 7.1 | 17.9 | 71.4 |
| *saade / sava / paune* times | 55 | 0.0 | 16.4 | 21.8 | 40.0 |
| spoken amount (*dedh hazaar*, *2 lakh*) | 20 | 0.0 | 20.0 | 50.0 | 55.0 |
| implicit city (the user's own) | 36 | 0.0 | 52.8 | 69.4 | 52.8 |
| colloquial city name (*Bombay*, *Dilli*) | 11 | 9.1 | 36.4 | 54.5 | 72.7 |

By task type, the 1.7B model is strongest on single calls (74.6%), declining out-of-scope requests (92.3%) and multi-turn clarification (72.2%), and weakest on parallel calls (55.2%). By script: Latin-script Hinglish 76.6%, Devanagari 63.7%, and 61.1% on the 36 messages written mostly in English.

**Robustness to chat-style spelling** (*nhi*, *kro*, *plz*). On the 317 test messages that the noise injector changed, accuracy drops by 2.2 points for the 1.7B model (77.6 → 75.4) and 3.5 points for the 0.6B model (59.3 → 55.8).

**Outside test set: Hinglish-FC.** This model was not trained on Hinglish-FC's templates; its only shared source is the Hinglish-TOP *train* split. Turn-correct accuracy on the 674-turn test (Hinglish-FC's model numbers are from its model card):

| Model | All (674) | Hinglish-TOP, human-written (300) | Template (294) | AI-drafted, reviewed (80) |
|---|---|---|---|---|
| Qwen3-0.6B zero-shot (this project's prompt) | 14.0 | 0.0 | 23.1 | 32.5 |
| Qwen3-1.7B zero-shot (this project's prompt) | 28.8 | 1.0 | 52.4 | 46.2 |
| Qwen3-1.7B base (Hinglish-FC's prompt, from its model card) | 27.7 | 8.0 | 46.9 | 31.3 |
| Qwen3-0.6B + LoRA (this project) | 43.3 | 32.0 | 55.4 | 41.2 |
| **Qwen3-1.7B + LoRA (this project)** | **54.4** | 42.0 | 67.0 | 55.0 |
| Hinglish-FC v2 (Qwen3-1.7B, trained on its own train split) | 73.6 | 60.7 | 85.7 | 77.5 |

This project's converted test and scorer give the base model 28.8%, close to the 27.7% Hinglish-FC reports with its own prompt and scorer. Fine-tuning here nearly doubles that. Hinglish-FC's own model stays ahead on its test set, as expected for in-distribution training (9,200 examples, including the same template families). The model here transfers without having seen those templates, but it rarely asks for clarification in Hinglish-FC's style (8/53 versus 36/53).

**Training.** 2,803 examples: 1,338 from this pipeline, 165 noisy copies of them, 850 Hinglish-TOP and 450 xLAM. Tool lists are shuffled and subsetted per example. LoRA r=16 on all linear layers, 2 epochs, learning rate 2e-4, one free Kaggle T4 per model: 199 minutes for 1.7B and 160 minutes for 0.6B. An early run was about 5× slower: `torch.cuda.is_bf16_supported()` returns True on a T4 through emulation, so training ran in emulated bf16. The scripts now choose fp16 on GPUs older than compute capability 8.0.

### Is the bottleneck Hinglish or calendar arithmetic?

The error analysis above points at dates. To test that, prompt v2 (`HTB_PROMPT=v2`) adds two things to the system prompt:
- the dates of this week and next week (*"Calendar: this week Mon 2027-01-25, …"*), so "coming Friday" becomes a lookup instead of a calculation;
- one rule for spoken times and amounts (*sava N* is N:15, *paune N* is N-1:45, *dedh hazaar* is 1500).

Everything else is identical: the same 2,803 training examples and the same test examples. Only the system prompt changes, which makes it about 20% longer. The 1.7B model trained for 1.9 epochs instead of 2 to stay within the same time budget.

| Model | Prompt v1 | Prompt v2 | Change |
|---|---|---|---|
| **Qwen3-1.7B + LoRA, 155 date/time examples** | 40.0 | **58.7** | **+18.7** (McNemar p < 0.0001) |
| Qwen3-1.7B + LoRA, the other 548 examples | 83.0 | 80.8 | −2.2 (p = 0.10, not significant) |
| Qwen3-1.7B + LoRA, all 703 | 73.5 | 76.0 | +2.5 (p = 0.09) |
| Qwen3-0.6B + LoRA, all 703 | 59.3 | 60.5 | +1.2 |
| Qwen3-1.7B zero-shot, all 703 | 29.0 | 27.7 | −1.3 |
| Gemma 4 26B, the 695 examples it answered with both prompts | 80.1 | 80.7 | +0.6 |

| Phenomenon (1.7B + LoRA) | n | Prompt v1 | Prompt v2 |
|---|---|---|---|
| weekday reference | 56 | 17.9 | 41.1 |
| *saade / sava / paune* time | 55 | 21.8 | 47.3 |
| *kal* | 57 | 70.2 | 84.2 |
| *parso* | 13 | 38.5 | 61.5 |
| spoken amount | 20 | 50.0 | 45.0 |

**Findings:**
- **The small model's date errors are mostly arithmetic.** With the calendar in front of it, the fine-tuned 1.7B model fixes 35 date and time examples and breaks 6. Weekday references and spoken times more than double. Spoken amounts do not improve, so that rule alone is not enough.
- **Context alone does not help.** The untrained base model does not use the calendar (29.0 → 27.7). Gemma 4 26B barely needs it (80.1 → 80.7), because it already does the arithmetic. The gain needs both the context and fine-tuning.
- **Unchanged elsewhere:** robustness to noisy spelling (−1.6 points with v2, −2.2 with v1) and Hinglish-FC, whose arguments keep the user's words (53.9 vs 54.4).

v1 stays the default prompt, so every number above it in this README is reproducible.

### Real users' messages

The synthetic test covers the targeted phenomena, but not how people really type. Two volunteers, native Hinglish speakers living in Jaipur, wrote requests in their own words on their phones (WhatsApp and a notes app), for situations from a list of everyday tasks; 80 of them are app requests. Eight of one writer's messages were used as style examples for v3's training data (next section), so they are left out. Every label was then checked by hand: 4 messages were removed because they have two reasonable readings or contradict their own context, and 2 were relabelled to the test set's convention that booking a ticket has no tool. That leaves 68. The messages are not released, for privacy; only the results are.

They are much harder than the synthetic test: misspellings and autocorrect, several requests in one message, details left out without saying so, and paraphrases the generator never produced. Models run as 8-bit GGUFs on a laptop CPU; Gemma through its API.

| Model | All 68 | Writer A (46) ᵃ | Writer B (22) ᵇ |
|---|---|---|---|
| Qwen3-1.7B, zero-shot | 19.1 | 21.7 | 13.6 |
| Qwen3-1.7B + LoRA v1 | 41.2 | 41.3 | 40.9 |
| Qwen3-1.7B + LoRA v2 (calendar prompt) | 38.2 | 43.5 | 27.3 |
| **Qwen3-1.7B + LoRA v3** | **54.4** | 47.8 | **68.2** |
| Qwen3-1.7B + LoRA v3, 4-bit | 45.6 | 50.0 | 36.4 |
| Qwen3-0.6B + LoRA v3 | 29.4 | 34.8 | 18.2 |
| Gemma 4 26B | 50.0 | 56.5 | 36.4 |

ᵃ The writer whose typing style v3's new training data imitates. ᵇ A writer the generator never saw.

- **v3 is the best model on real messages**, ahead of the 26B hosted model (54.4 vs 50.0, not significant at n = 68), and clearly ahead of v1: it fixes 11 messages and breaks 2 (exact McNemar p = 0.02).
- **The gain is largest for the writer who was not imitated**: 6 fixed, none broken (p = 0.03). Copying one person's typing habits taught something general about phone-typed requests, rather than one person's quirks.
- **Real text punishes compression and size.** 4-bit costs 9 points here (4 points on the synthetic test), and the 0.6B model, at 68.7 on the synthetic test, falls to 29.4. The 8-bit 1.7B is the model to ship.
- **The calendar prompt (v2) did not transfer** to real messages (38.2), unlike on the synthetic date questions.
- **Remaining errors:** wrong argument values (11 of 31), asking when everything needed was given (8), and guessing a missing detail instead of asking (4, down from 9 for v1).

### v3: training data in a real writer's typing style

v1's mistakes on real messages came from typos and autocorrect, and from guessing missing details instead of asking. v3 changes only the training data; the prompt (v1) and the test sets stay the same.

- **907 new verified examples** written by the teacher model in one real writer's typing style: for each scenario it sees five of her messages and copies her habits, including misspellings, run-together words and stray full stops (`htb generate --imitate`). The scenarios lean towards follow-up questions (30%) and requests to decline (15%), including everyday out-of-scope requests such as booking a doctor or a bus.
- **Phone-style noise:** an extra copy of 30% of the training examples with spelling variants, autocorrect look-alikes and run-together words (`htb noisify --style phone`).
- 4,214 training rows in total; 1.7 epochs within the same Kaggle time budget.

| Qwen3-1.7B + LoRA | v1 | v3 | |
|---|---|---|---|
| Benchmark test set (703) | 73.5 | **78.8** | +64 fixed / −27 broken, p = 0.0001 |
| Follow-up questions (`clarify`, 77) | 71.4 | **90.9** | p = 0.0003 |
| False calls | 13.7% | **3.0%** | |
| Messages with typos (317) | 75.4 | **82.0** | |
| Hinglish-FC (674), asks a follow-up when needed | 54.4, 8/53 | 56.7, **19/53** | |
| Real users (68) | 41.2 | **54.4** | p = 0.02 |

The 0.6B model gains even more on the test set (59.3 → 68.7, p < 0.0001), but not on real messages (above). Halfway through training, the 1.7B model over-corrected and asked follow-up questions even when nothing was missing; by the end of training this had settled.

v3 replaced v1 only after passing the [release gate](#operations): better overall, and no significant drop in any category or script ([record](reports/releases/qwen3-1.7b-v3.json)).

## Limitations

- The test-set messages are synthetic: an LLM wrote them from controlled hints. They cover the targeted Hinglish phenomena reliably, but are cleaner than real chat input. On real users' messages every model scores far lower (54.4 for the best one).
- The real-user set is small: 68 messages from two writers in one city, labelled and reviewed by one person. Only large differences are significant, and other regions and age groups may type differently.
- Every example passed a round-trip check by one of the verifier models (Gemma 4 31B, gpt-oss-120b, Qwen3.8-27B), so those models are flagged as optimistic in the results. Test candidates that all verifiers rejected were still hand-reviewed, which reduces this bias.
- Short cab requests with no other detail (*Book an auto to the railway station*) get a needless follow-up question at every time of day tried, although v3 gets 79% of the test set's cab requests right. This was found while choosing the demo's examples (`scripts/demo_examples.py`).
- One annotator reviewed the test set. The 558 examples that the primary verifier confirmed and that fell outside the random audit were not checked by hand. In the audit, 2 of 62 such examples were wrong (3.2%, 95% CI 0.4–11.2%), so roughly 18 of those 558 may still be wrong.

More detail is in the [datasheet](docs/DATASHEET.md).

## Related work

- **Tool-calling benchmarks.** [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) set the standard categories (simple, parallel, relevance, irrelevance) that this benchmark follows. [BFCL-Hi](https://arxiv.org/abs/2508.19831) and [MLCL](https://arxiv.org/abs/2601.05366) translate BFCL queries into Hindi and other languages. Both use formal, translated Hindi with generic tools. This benchmark targets what Indian users actually type: romanized, code-mixed Hinglish, India-specific services (UPI, PNR, 3AC), and spoken forms of dates, times and amounts.
- **Hinglish tool calling.** The closest work is [Hinglish-FC](https://huggingface.co/datasets/MukulVashistha/hinglish-fc-test) (Vashistha, 2026). It is a 674-turn test set: 300 human-written turns converted from [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset), plus template and AI-drafted business turns. It comes with a QLoRA-tuned Qwen3-1.7B. Its Hinglish-TOP arguments keep the user's exact words, it has 8 Devanagari turns, and its model rarely declines unsupported requests that resemble an offered tool (4/21). This benchmark complements it. Here relative dates, spoken times and amounts must be resolved to absolute values. About a sixth of the test set is in Devanagari (124 of 703). Multi-turn clarification, parallel calls and near-miss requests to decline are included, and every result is sliced by Hinglish phenomenon.
- **Code-mixing and LLMs.** [CodeMixBench](https://arxiv.org/abs/2505.05063) finds that Hinglish prompts lower accuracy, most sharply for small models. [COMI-LINGUA](https://arxiv.org/abs/2503.21670) provides human-annotated Hinglish data for classic NLP tasks, and [Indi-RomCoM](https://arxiv.org/abs/2606.30790) tests instruction following in romanized Indic-English. None of them covers structured actions.
- **Small models for function calling.** [TinyAgent](https://arxiv.org/abs/2409.00608) and Google's [FunctionGemma](https://blog.google/technology/developers/functiongemma/) show that small fine-tuned models can handle tool calls on-device. [TinyLLM](https://arxiv.org/abs/2511.22138) finds 1–3B models clearly ahead of sub-1B ones. This project tests whether that holds for code-mixed input, at 0.6B and 1.7B parameters.
- **Spoken requests.** NPCI's [Hello! UPI](https://npci.org.in/what-we-do/hello-upi/product-overview) lets people make UPI payments by talking, in Hindi or English, and [VoiceAgentBench](https://arxiv.org/abs/2510.07978) tests spoken tool use in Hindi and other Indian languages. This project works on typed text; spoken requests are on the roadmap.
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

**Test set.** Candidates come from separate scenario seeds. Some candidates the primary verifier did not confirm: only a fallback agreed, no verifier agreed, or the script label was corrected. All of those are checked by hand, plus a blind random 10% audit of the ones it did confirm. Checking happens in an offline review page (keyboard-driven: accept, reject, or edit the label). Of the 158 candidates checked, 13 were rejected and 1 label was corrected. The rejected ones had two reasonable readings, contradicted the labelling rules used elsewhere (a flight *booking* treated as a search), labelled a weather question as out of scope, or read like no real message. The audit gives the error rate of the examples accepted without review: 2 of 62 (3.2%, 95% CI 0.4–11.2%).

Script tags are then re-derived from the text (`python scripts/retag_script.py data/test.jsonl --write`). Asked for "mostly Indian English", the teacher model often wrote Hindi-grammar Hinglish instead (*Bhai mujhe October ke transactions check karne hai*), so 114 of the 150 examples tagged English are tagged as romanized Hinglish. The final mix is 543 romanized Hinglish, 124 Devanagari and 36 mostly-English examples.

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

`training/` holds a self-contained LoRA pipeline (transformers + peft). The loss is masked to the assistant's answer. On GPUs without native bf16 (T4, P100) it trains in fp16 with the LoRA weights kept in fp32. It fits a free 16 GB Kaggle or Colab GPU for models up to ~2B parameters.

- `--time-budget-min` times a few training examples first, then lowers the epochs (or the number of examples) so training ends within the budget.
- `--resume` continues from the newest complete checkpoint.

```bash
scripts/make_kaggle_bundle.sh data/splits data/test.jsonl   # data -> dist/kaggle_bundle (a Kaggle dataset)
# then run training/kaggle_finetune.ipynb on a T4 x2. For Qwen3-1.7B and 0.6B in parallel it runs
#   LoRA fine-tuning -> predictions on test / noisy test / Hinglish-FC -> zero-shot predictions.
htb eval --examples data/test.jsonl --predictions preds/qwen3-1.7b-lora-test.jsonl

# on a laptop: merge the adapter and quantize to a 4-bit GGUF for llama.cpp
python scripts/export_gguf.py --base Qwen/Qwen3-1.7B --adapter <adapter dir> --out models \
    --name hinglish-toolbench-qwen3-1.7b --llama-cpp-src <llama.cpp> --quantize <llama-quantize>
```

Free notebook sessions get cut off, so the notebook stops at once if no `HF_TOKEN` secret is set. While it runs, it uploads predictions, adapters, logs and checkpoints to a private Hugging Face repo every 10 minutes. Run again, it restores them and continues where it stopped. It is generated by `training/build_notebook.py`, with the training scripts embedded.

## Serving

The model only *proposes* actions. Every call is validated against the tool schemas before anything runs, and invalid calls are reported, never executed. The demo runs valid calls against a mock backend that returns fake, deterministic data.

```bash
pip install -e ".[serve]"

# the small model on CPU, through llama.cpp's OpenAI-compatible server
llama-server -hf Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF:Q8_0 --port 8080 --jinja -np 1
htb serve --provider local --model qwen3-1.7b-lora-v3 \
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

**Monitoring.** `GET /metrics` serves Prometheus metrics: requests by action, proposed calls by tool and validity, backend errors, and a latency histogram. `GET /api/stats` gives the same as JSON (with median and 90th-percentile latency), and the demo page shows it. Only counts and timings are kept, never message text.

**MCP.** `htb mcp` exposes the model as an [MCP](https://modelcontextprotocol.io) server over stdio, with an `understand_request` tool and the tool schemas as a resource. An agent can then hand Hinglish requests to the small local model and get validated calls back.

**Docker.** `deploy/Dockerfile` bundles a pinned llama.cpp server and the API in one CPU-only image (`docker run -p 7860:7860 -e MODEL_HF=Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF:Q8_0 …`). `scripts/deploy_space.py` deploys it as a Hugging Face Docker Space, which needs a paid plan.

### In the browser

The [live demo](https://huggingface.co/spaces/Rehan2424/hinglish-toolbench) needs no server. Everything runs in the visitor's browser tab:

- the model: llama.cpp compiled to WebAssembly ([wllama](https://github.com/ngxson/wllama), pinned and checked against the npm registry's hash) loads the 8-bit GGUF from the Hub, on the GPU through WebGPU when available, otherwise on the CPU threads;
- the logic: [Pyodide](https://pyodide.org) runs this package itself, so the prompt, the parser, the schema validation and the mock tools are the same code as the benchmark and the HTTP service (`htb.web_api`, built on `assistant.build_prompt` and `assistant.read_reply`).

Nothing the visitor types leaves the device. As in a real app, a request that moves money (a transfer, a bill, a recharge, a food order) runs only after the visitor confirms it. `scripts/build_web.py` builds the site from `web/`, serves it locally with the cross-origin isolation headers that multi-threaded WebAssembly needs, and deploys it as a free static Space. `?test=1` runs a self-test that a headless browser can drive.

Measured on the same 2019 laptop as above (Chrome, 4 threads; WebGPU failed on its integrated GPU, so the page fell back to the CPU):

- **Nearly the same answers as native llama.cpp:** over two runs of the demo's first 9 example requests, 17 of 18 raw outputs were byte-identical to `llama-server` with the same GGUF. The other was a close call tipped the other way (a departure time of 07:30 instead of 07:00); WebAssembly and native kernels do not round in exactly the same way.
- **Speed:** 8–31 s per answer, about 2.5 times native llama.cpp on the same machine (4–12 s).
- **First load:** reading the fixed instructions and tool schemas (1,662 tokens) takes 3.5 minutes on this CPU. So the page saves that work once (`?export_state=1`: llama.cpp's KV cache, 191 MB, stored next to the model on the Hub), and a visitor downloads it instead; the page is then ready about 5 s after the model loads. The model (1.8 GB, 15 minutes on the connection used here) is kept by the browser for later visits.
- **Before anything is downloaded**, the example buttons show answers the page recorded in its self-test. Every example is checked by `scripts/demo_examples.py`: llama.cpp must answer it correctly at six dates and times of day, and the page itself at every time tried (two to four runs each). Requests that failed somewhere were dropped, among them the train search at the top of this README: in the browser, around 1–2 a.m., it twice gave a departure after 07:30 instead of 07:00.

## Operations

How a model gets from training data to the demo, and how a new version is allowed to replace the old one:

| Stage | What is recorded or checked | Where |
|---|---|---|
| Data | every training bundle gets a manifest: sha256 and row count per file, git commit, noise settings | `scripts/make_kaggle_bundle.sh` → `MANIFEST.json` |
| Training | time-budgeted, resumable runs; checkpoints synced to a private Hub repo every 10 minutes; a training summary per run | `training/`, `train_summary.json` |
| Evaluation | test set, typo copies, Hinglish-FC and the real-user set, with confidence intervals | `htb compare`, `htb eval-external` |
| Release gate | the candidate must not be significantly worse than the current release overall, in any category or script (paired exact McNemar), or on real users; parse rate ≥ 99%. Exit code 1 blocks the release | `scripts/release_gate.py` → `reports/releases/` |
| Registry | one record per model version: data hash, hyperparameters, file hashes, scores, gate result | `scripts/register_model.py` → `reports/registry.json` |
| Publishing | GGUFs, adapter and model card in one commit per release, tagged (`v3`), so older versions stay downloadable | `scripts/publish_model.py` |
| CI/CD | lint and tests on Python 3.10–3.12 and a build of the browser demo on every push; publishing a GitHub release redeploys the demo | `.github/workflows/` |
| Monitoring | Prometheus metrics and a stats endpoint on the HTTP service | `src/htb/monitoring.py` |

The registry today (`python scripts/register_model.py --table`; task accuracy, real users on the 8-bit GGUF):

| Model | Prompt | Training rows | Test (703) | Typo copies (317) | Real users (68) | Release gate |
|---|---|---|---|---|---|---|
| qwen3-1.7b-v1 | v1 | 2,803 | 73.5 | 75.4 | 41.2 | (first release) |
| qwen3-1.7b-v2 | v2 | 2,803 | 76.0 | 77.3 | 38.2 | pass vs v1; not promoted (lower on real users, superseded by v3) |
| qwen3-0.6b-v3 | v1 | 4,214 | 68.7 | 69.1 | 29.4 | (small variant) |
| **qwen3-1.7b-v3** | v1 | 4,214 | **78.8** | **82.0** | **54.4** | **pass** vs v1 |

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
  assistant.py    live inference: build_prompt -> any model -> read_reply (parse, validate)
  server.py       FastAPI service and demo page (demo.html)
  monitoring.py   Prometheus metrics and request stats (no message text)
  web_api.py      JSON entry points for the in-browser demo (runs in Pyodide)
  mcp_server.py   MCP server
  mock_backend.py fake tool implementations for the demo
  whatsapp.py     WhatsApp chat export parser (real-user data)
  cli.py          `htb` command
training/         LoRA fine-tuning, batched inference, Kaggle notebook
web/              in-browser demo: page, script, model list
deploy/           CPU Docker image (llama.cpp + API), Space and model cards
scripts/          pool building, Kaggle bundle, GGUF export, release gate, registry,
                  model publishing, demo build and deploy, speech transcription
reports/          release records and the model registry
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
- [x] Generate and verify the training set (first release: 1,338 examples plus outside data)
- [x] Hosted API and zero-shot baselines
- [x] LoRA fine-tuning of 0.6B and 1.7B models; robustness to noisy spelling; Hinglish-FC transfer
- [x] 4-bit quantization and CPU latency benchmark
- [x] FastAPI service, demo page, MCP server
- [x] Test set review: 158 candidates checked by hand, 13 rejected, 1 relabelled; audit error rate 3.2%
- [x] Publish the dataset with a datasheet ([Hugging Face](https://huggingface.co/datasets/Rehan2424/hinglish-toolbench), built by `scripts/release_dataset.py`)
- [x] Date-resolution study: a two-week calendar in the prompt lifts date/time accuracy from 40.0 to 58.7 (prompt v2)
- [x] Real-user test set: 68 requests typed by two volunteers, labels reviewed by hand (spoken requests in progress)
- [x] v3: training data in a real writer's typing style, phone-style noise (+13.2 points on real users)
- [x] Release gate, model registry, data manifests, monitoring, CI/CD
- [x] Model on the Hugging Face Hub; live demo that runs in the browser
- [ ] Ablations (data size, outside data, noisy copies), several seeds
- [ ] Spoken requests: transcribe recorded voice notes with Whisper and measure how much accuracy drops from typed text

## License

Code is MIT-licensed. The dataset will be released under CC BY 4.0.

Outside data: Hinglish-TOP (Agarwal et al., 2023; Google Research, Apache-2.0), xLAM function-calling-60k (Liu et al., 2024; Salesforce, CC-BY-4.0) and Hinglish-FC (Vashistha, 2026; Apache-2.0 / CC-BY-4.0).
