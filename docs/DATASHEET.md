# Datasheet: Hinglish ToolBench

Following the structure of *Datasheets for Datasets* (Gebru et al., 2021).

## Motivation

**Purpose.** To measure and improve how well language models turn requests written the way Indian users type (romanized code-mixed Hinglish, Devanagari Hindi, Indian English) into structured tool calls. Existing tool-calling benchmarks are English-first. The Hindi variants that exist (BFCL-Hi, MLCL) translate English queries into formal Hindi, which is not how most users write. Hinglish-FC (2026), the closest related set, keeps date and time arguments as the user's exact words and has little Devanagari. This dataset tests resolving spoken dates, times and amounts to exact values, across Roman and Devanagari script and Indian English.

**Creators.** Rehan Chouhan (IIT Roorkee), as an independent project. No external funding.

## Composition

**Instances.** Each instance is one conversation that ends with a user turn, plus:

- `context`: the current date and time and the user's city, both of which the request may refer to implicitly;
- `expected`: what the assistant should do next. Either `call` with one or more tool calls, `clarify` (a required argument is missing), or `respond` (no tool fits);
- `category`: `single`, `parallel`, `multi_turn`, `clarify` or `irrelevant`;
- `script`: `roman`, `devanagari` or `english`;
- `meta`: how the instance was produced (sampler hints, teacher model, which verifier accepted it).

**Tools.** 17 fictional APIs across banking, travel, food, productivity and utilities (`src/htb/tools.py`). They are deliberately generic and do not correspond to any real bank, airline or delivery service.

**Splits.**

| split | size | how it was checked |
| --- | --- | --- |
| train | 2,245 (907 of them in one real writer's typing style) | automatic round-trip verification |
| dev | 71 | automatic round-trip verification |
| test | 703 | flagged examples plus a random 10% audit checked by hand (145 kept of 158 checked); the rest by automatic verification |

The test set comes from a separate scenario seed. Messages that appear in the test set (after normalization) are removed from train and dev.

**Personal information.** None of it is real. Person names are common Indian first names. Phone numbers, PNRs and order ids are random strings in valid formats; a random 10-digit mobile number may coincide with a real one, but it is not associated with any person. Restaurant names are invented.

## Collection process

1. **Label first.** A scenario sampler (`src/htb/gen/sampler.py`) draws a tool call with valid arguments, a date and city context, a category, a script, and *phrasing hints*: the surface forms the message must use, such as `parso` for the day after tomorrow, `saade 7` for 7:30, or `dedh hazaar` for 1,500. Every label is valid by construction and checked against the tool schemas. The first pools (`test_pool`, `train_a`) used uniformly spread dates. Later pools (`test_pool_b`, `train_b`) weight dates toward the near term and amounts toward spoken forms, because uniform sampling made *kal*, *parso* and *lakh* too rare to measure. The pool each instance came from is visible from its id prefix.
2. **Phrasing.** A teacher LLM writes the user's message(s) from the scenario and hints. Teachers: Gemini 3.5 Flash-Lite and Gemini 3.1 Flash-Lite (Google Gemini API, November 2026).
3. **Lint.** Automatic checks for script (Devanagari share), leaked field names or ISO dates, and presence of ids. A message requested in Devanagari but written fully in Latin script is relabelled `roman`. After the review, script tags of Latin-script messages are re-derived from the text (`scripts/retag_script.py`: English function words against Hindi ones), for the test set and, in the released files, for train and dev. The teacher often wrote Hindi-grammar Hinglish when asked for Indian English, so 114 of 150 `english` test examples became `roman`. The final test mix is 543 `roman`, 124 `devanagari` and 36 `english`.
4. **Round-trip verification.** A different model receives only the conversation and must produce the label. Verifiers are tried in order (Gemma 4 31B, then gpt-oss-120b and Qwen3.8-27B on Groq), and an instance is kept if any of them recovers the label exactly. Instances that no verifier recovers are rejected, but they are kept for analysis and some are offered for test-set review.
5. **Human review (test only).** Examples the primary verifier did not confirm (96), plus a blind random 10% audit of those it did (62), were reviewed by the author in an offline tool (`htb review`): accepted, rejected or relabelled. 13 were rejected (two reasonable readings, labels that contradict the conventions used elsewhere, a weather question labelled as out of scope, or messages no real user would write) and 1 label was corrected. The rest of the test set (558) was accepted on the primary verifier's confirmation. In the audit, 2 of 62 confirmed examples were wrong (3.2%, 95% CI 0.4–11.2%), so roughly 18 of those 558 may still be wrong.

## Preprocessing

Normalized-text de-duplication within and across splits; removal of test overlap from train/dev; no other filtering or editing of messages.

## Uses

**Intended.** Evaluating tool-calling models on code-mixed Indian input; training small task-specific models (the companion LoRA models were trained on the train split); studying synthetic-data verification.

**Not intended.** Evaluating real products' safety or compliance; any use that treats the fictional APIs or the generated identifiers as real.

## Known limitations

- **Synthetic text.** Messages were written by an LLM following hints, not by real users. They cover the targeted phenomena reliably but are likely cleaner and more uniform than real chat input. There are no typos from speech-to-text, little slang beyond the hint inventory, and mostly Hindi-belt usage.
- **Verifier selection bias.** Train, dev and test candidates passed a round-trip check by Gemma 4 31B, gpt-oss-120b or Qwen3.8-27B. These models therefore score optimistically on this data and are reported separately from other baselines. Test candidates that no verifier confirmed were always sent to human review to reduce this bias.
- **Single annotator.** One person reviewed the test set, so some label errors and some subjective decisions on ambiguous phrasings remain. Examples outside the review and audit rely on verifier agreement (audit error rate 3.2%).
- **Time window.** Contexts fall between November 2026 and March 2027, and relative-date resolution follows the conventions stated in the system prompt.
- **Exact-match scoring** of dates, amounts and enums is strict by design. Free-text fields use fuzzy matching with listed paraphrases, which can still under-credit valid wordings.

## Distribution and maintenance

Released on the Hugging Face Hub ([Rehan2424/hinglish-toolbench](https://huggingface.co/datasets/Rehan2424/hinglish-toolbench)) under CC BY 4.0, with the generation code (MIT) in this repository. The data was generated through the Gemini and Groq APIs. Anyone planning commercial use should check those providers' terms on using model outputs. Issues and corrections can be reported through the GitHub repository.
