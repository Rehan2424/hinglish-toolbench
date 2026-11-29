"""Train/dev splitting, de-duplication, and test-set review."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Any

from .eval.matching import norm_text
from .schema import Example, Expected
from .tools import canonicalize


def dedupe_key(ex: Example) -> str:
    return " | ".join(norm_text(m.content) for m in ex.messages if m.role == "user")


def dedupe(examples: list[Example], exclude: set[str] | None = None) -> list[Example]:
    """Drop exact duplicates (after normalization) and anything whose key is in ``exclude``."""
    seen = set(exclude or ())
    out = []
    for ex in examples:
        key = dedupe_key(ex)
        if key not in seen:
            seen.add(key)
            out.append(ex)
    return out


def split_train_dev(examples: list[Example], dev_frac: float, seed: int
                    ) -> tuple[list[Example], list[Example]]:
    """Stratified by category so dev mirrors train's task mix."""
    rng = random.Random(seed)
    by_cat: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_cat[ex.category].append(ex)
    train, dev = [], []
    for cat in sorted(by_cat):
        items = by_cat[cat][:]
        rng.shuffle(items)
        k = round(len(items) * dev_frac)
        dev += items[:k]
        train += items[k:]
    rng.shuffle(train)
    rng.shuffle(dev)
    return train, dev


def plan_review(examples: list[Example], primary: str, audit_frac: float, seed: int = 0
                ) -> tuple[list[Example], list[Example]]:
    """Split test candidates into (to review by hand, accepted without review).

    Flagged for review: the primary verifier did not recover the label (only a
    fallback did, or none did) or the script label was corrected. Of the examples
    the primary verifier confirmed, a random ``audit_frac`` is reviewed too, which
    measures the error rate of the ones accepted without review. The reason is kept
    in ``meta["review_reason"]``; the review page does not show it, so audits are blind.
    """
    rng = random.Random(seed)
    flagged, confirmed = [], []
    for ex in examples:
        by = ex.meta.get("verified_by")
        if by is None:
            reason = "no verifier agreed"
        elif primary not in by:
            reason = "only a fallback verifier agreed"
        elif ex.meta.get("script_relabelled"):
            reason = "script relabelled"
        else:
            confirmed.append(ex)
            continue
        flagged.append(ex.model_copy(update={"meta": {**ex.meta, "review_reason": reason}}))
    rng.shuffle(confirmed)
    k = round(len(confirmed) * audit_frac)
    audit = [ex.model_copy(update={"meta": {**ex.meta, "review_reason": "audit"}})
             for ex in confirmed[:k]]
    auto = [ex.model_copy(update={"meta": {**ex.meta, "auto_accepted": True}})
            for ex in confirmed[k:]]
    to_review = flagged + audit
    rng.shuffle(to_review)
    return to_review, auto


def apply_review(candidates: list[Example], decisions: dict[str, Any], reviewer: str = "human"
                 ) -> tuple[list[Example], dict]:
    """Build the test set from reviewer decisions exported by the review page.

    Accepted examples keep their label unless the reviewer edited it; edited labels
    are re-validated strictly. Undecided examples are left out.
    """
    out, stats = [], defaultdict(int)
    for ex in candidates:
        d = decisions.get(ex.id)
        audit = ex.meta.get("review_reason") == "audit"
        if not d:
            stats["undecided"] += 1
            continue
        if audit:
            stats["audit_reviewed"] += 1
        if d.get("decision") != "accept":
            stats["rejected"] += 1
            if audit:
                stats["audit_errors"] += 1
            continue
        meta = {**ex.meta, "reviewed_by": reviewer, "human_reviewed": reviewer == "human"}
        expected = ex.expected
        if d.get("expected") is not None:
            expected = Expected.model_validate(d["expected"])
            for c in expected.tool_calls:
                canonicalize(c.name, c.arguments)
            if expected.model_dump() != ex.expected.model_dump():
                meta["label_edited"] = True
                stats["edited"] += 1
                if audit:
                    stats["audit_errors"] += 1
        if d.get("comment"):
            meta["review_comment"] = d["comment"]
        out.append(ex.model_copy(update={"expected": expected, "meta": meta}))
        stats["accepted"] += 1
    return out, dict(stats)


def review_payload(examples: list[Example]) -> list[dict]:
    from .prompting import WEEKDAYS

    rows = []
    for ex in examples:
        attempts = ex.meta.get("verify_attempts", [])
        rows.append({
            "id": ex.id,
            "category": ex.category,
            "script": ex.script,
            "now": ex.context.now,
            "weekday": WEEKDAYS[ex.context.dt.weekday()],
            "city": ex.context.city,
            "messages": [m.model_dump() for m in ex.messages],
            "expected": ex.expected.model_dump(),
            "verified_by": ex.meta.get("verified_by"),
            "attempts": [{"verifier": a["verifier"], "output": a["output"][:600]}
                         for a in attempts if not ex.meta.get("verified_by")],
            "hard_negative": ex.meta.get("hard_negative"),
        })
    return rows


def render_review_html(examples: list[Example], title: str = "Test set review",
                       suggestions: dict[str, Any] | None = None) -> str:
    """``suggestions`` (id -> {"decision", "comment"}) are shown as hints only; every
    example stays undecided until the reviewer presses Accept or Reject."""
    from importlib.resources import files

    template = files("htb").joinpath("review_template.html").read_text(encoding="utf-8")
    rows = review_payload(examples)
    for row in rows:
        if suggestions and row["id"] in suggestions:
            sug = suggestions[row["id"]]
            row["suggestion"] = {"decision": sug.get("decision"), "comment": sug.get("comment", "")}
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    return template.replace("__TITLE__", title).replace("__DATA__", data)
