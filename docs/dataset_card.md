---
license: cc-by-4.0
language:
- hi
- en
pretty_name: Hinglish ToolBench
size_categories:
- 1K<n<10K
task_categories:
- text-generation
tags:
- function-calling
- tool-use
- hinglish
- code-mixing
- devanagari
- synthetic
- benchmark
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/dev.jsonl
  - split: test
    path: data/test.jsonl
---

# Hinglish ToolBench

Requests written the way Indian users type (romanized Hinglish, Devanagari Hindi and Indian English), each paired with the exact tool calls an app assistant should make. The hard part is resolution: *kal* is tomorrow or yesterday depending on the request, *saade 7* is 7:30, *dedh hazaar* is 1,500, and a missing detail must be asked for, not guessed.

- **Code, scorer and full results:** [github.com/Rehan2424/hinglish-toolbench](https://github.com/Rehan2424/hinglish-toolbench)
- **Model trained on this data:** [Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF](https://huggingface.co/Rehan2424/hinglish-toolbench-qwen3-1.7b-GGUF)
- **In-browser demo:** [Rehan2424/hinglish-toolbench](https://huggingface.co/spaces/Rehan2424/hinglish-toolbench)

## Splits

| split | examples | how it was checked |
| --- | --- | --- |
| train | 2,245 | automatic round-trip verification |
| validation | 71 | automatic round-trip verification |
| test | 703 | 158 checked by hand (13 rejected, 1 corrected); the rest by verification, with a measured error rate of 3.2% |

**Test set by task type:** single call 331, parallel calls 96, multi-turn 108, clarify (a required detail is missing) 77, irrelevant (no tool fits, including near misses such as booking a ticket when only search exists) 91.

**Test set by script:** Roman Hinglish 543, Devanagari 124, mostly-English 36.

Of the training examples, 907 (`style_imitation = true`) were written in the typing style of one real user: short messages, phone spellings, autocorrect slips. None of that user's own messages are in the dataset. The test set is drawn from a separate scenario seed, and messages that also appear in it (after normalization) were removed from train and validation.

## Tools

17 fictional APIs in 5 domains (schemas in `tools.json`): banking (`check_balance`, `transfer_money`, `get_transactions`, `pay_bill`, `recharge_mobile`), travel (`search_trains`, `check_pnr_status`, `search_flights`, `book_cab`), food (`search_restaurants`, `order_food`, `track_order`), productivity (`set_reminder`, `set_alarm`, `create_calendar_event`) and utilities (`get_weather`, `convert_currency`). They do not correspond to any real bank, airline or delivery service.

## Format

`data/*.jsonl` (what `load_dataset` reads):

| field | meaning |
| --- | --- |
| `id` | example id; the prefix shows the generation pool |
| `category` | `single`, `parallel`, `multi_turn`, `clarify` or `irrelevant` |
| `script` | `roman`, `devanagari` or `english` |
| `now`, `city` | the user's current date-time and city; requests may refer to them implicitly |
| `messages` | the conversation so far, ending with a user turn |
| `action` | `call`, `clarify` or `respond` |
| `tool_calls` | JSON string: a list of `{"name", "arguments"}` (empty unless `action` is `call`) |
| `style_imitation`, `human_reviewed` | flags described above |
| `meta` | JSON string: generation hints, teacher model, which verifier accepted it, review notes |

```python
import json
from datasets import load_dataset

ds = load_dataset("Rehan2424/hinglish-toolbench")
ex = ds["test"][0]
print(ex["messages"][-1]["content"], ex["action"], json.loads(ex["tool_calls"]))
```

`native/*.jsonl` holds the same examples in the repository's own format, which its scorer reads directly:

```bash
pip install git+https://github.com/Rehan2424/hinglish-toolbench
htb eval --examples native/test.jsonl --predictions preds.jsonl   # preds: {"id": ..., "output": "<model reply>"}
```

**Scoring.** Task accuracy counts an example as solved only if the action, every tool name and every argument match; call order is ignored, and arguments equal to their defaults are dropped first. Dates, times, amounts and enums must match exactly; names and places are compared after resolving aliases (Bombay = Mumbai); free text such as reminder titles is matched by word overlap. The prompt that states the date conventions (weeks start on Monday, *kal* for plans means tomorrow, and so on) is in `src/htb/prompting.py`.

## How it was made

1. **Label first.** A sampler draws a valid tool call, a date and city context, a task type, a script and phrasing hints (for example `parso` for the day after tomorrow, or `dedh hazaar` for 1,500). Every label is correct by construction.
2. **Phrasing.** A teacher model (Gemini 3.5 Flash-Lite or 3.1 Flash-Lite) writes only the user's message from those hints.
3. **Lint.** Rule checks for script, leaked field names and required ids. Script tags of Latin-script messages are re-derived from the text, by comparing counts of English and Hindi function words.
4. **Round-trip verification.** A different model (Gemma 4 31B, then gpt-oss-120b, then Qwen3.8-27B) sees only the conversation and must reproduce the label exactly; otherwise the example is dropped.
5. **Human review (test only).** The 96 test examples the primary verifier did not confirm, plus a blind random 10% audit (62) of those it did, were checked by hand. 13 were rejected and 1 label was corrected. The audit found 2 errors in 62 (3.2%, 95% CI 0.4–11.2%), so roughly 18 of the 558 examples accepted on verification alone may still be wrong.

## Results on the test set

| model | task accuracy (95% CI) |
| --- | --- |
| Qwen3-1.7B, untrained | 29.0 (25.8–32.3) |
| Qwen3-1.7B + LoRA v1 | 73.5 (70.3–76.7) |
| Qwen3-1.7B + LoRA v3 (trained on this train split) | 78.8 (75.7–81.7) |
| Gemma 4 26B (hosted) ¹ | 80.2 (77.1–83.2) |

¹ Gemma 4 31B is one of the verifiers, so Gemma models score optimistically here. v3 and Gemma 26B are statistically tied (exact McNemar p = 0.49). See the repository for slices by task type, script and Hinglish phenomenon, and for results on real users' messages.

## Limitations

- **Synthetic text.** Messages come from an LLM following hints, so they are cleaner and more uniform than real chat. On 68 messages typed by real users (labels checked by hand; not released), the same model scores 54.4%, against 78.8% here.
- **Verifier bias.** Every example passed a check by one of the verifier models, so those models and their relatives are favoured.
- **One annotator** reviewed the test set.
- **Time window.** Contexts fall between November 2026 and March 2027.
- The companion models were also trained on outside data (Hinglish-TOP, xLAM). That data is not included here; get it from its sources under their own licenses.

## License and terms

CC BY 4.0. The messages were generated through the Gemini and Groq APIs; check those providers' terms before commercial use of model outputs. The generation code is MIT-licensed in the GitHub repository.

## Citation

```bibtex
@misc{chouhan2026hinglishtoolbench,
  title        = {Hinglish ToolBench: Tool Calling for Code-Mixed Indian Requests},
  author       = {Chouhan, Rehan},
  year         = {2026},
  howpublished = {\url{https://github.com/Rehan2424/hinglish-toolbench}}
}
```
