"""WhatsApp-style spelling noise that keeps every label valid.

Only filler words change (nahi -> nhi, karo -> kro, please -> plz). Numbers, names,
city names and every word that carries a date, time or amount (kal, parso, saade,
baje, hazaar...) are never touched, so the gold tool call stays correct. Used to
augment training data and to build a noisy copy of the test set for a robustness check.
"""

from __future__ import annotations

import random
import re

from ..schema import Example

# filler word -> ways people shorten it in chat
SHORTENINGS: dict[str, list[str]] = {
    "nahi": ["nhi", "nai"], "nahin": ["nhi"], "karo": ["kro"], "kar": ["kr"], "karna": ["krna"],
    "kardo": ["krdo"], "karke": ["krke"], "mujhe": ["mjhe", "mujhe"], "hai": ["h", "hai"],
    "hain": ["h"], "please": ["plz", "pls"], "kya": ["kya", "kia"], "aur": ["or"],
    "kyunki": ["kyuki", "kyuki"], "theek": ["thik"], "haan": ["ha", "haa"], "abhi": ["abi"],
    "batao": ["btao"], "bata": ["bta"], "chahiye": ["chaiye", "chahiye"], "yaar": ["yr", "yaar"],
    "achha": ["acha"], "accha": ["acha"], "matlab": ["mtlb"], "kuch": ["kch", "kuchh"],
    "raha": ["rha"], "rahi": ["rhi"], "rahe": ["rhe"], "wala": ["vala"], "wali": ["vali"],
    "zara": ["jara"], "jaldi": ["jldi"], "dekho": ["dkho"],
    "toh": ["to"], "bhi": ["b", "bhi"], "mera": ["mra", "mera"], "meri": ["mri", "meri"],
    "sakte": ["skte"], "sakta": ["skta"], "hoga": ["hga"], "thank you": ["thanku", "ty"],
}
_WORD = re.compile(r"\b(" + "|".join(sorted(map(re.escape, SHORTENINGS), key=len, reverse=True))
                   + r")\b", re.IGNORECASE)


def noisify_text(text: str, rng: random.Random, p: float = 0.6) -> str:
    def swap(m: re.Match) -> str:
        if rng.random() > p:
            return m.group(0)
        return rng.choice(SHORTENINGS[m.group(0).lower()])

    out = _WORD.sub(swap, text)
    if rng.random() < 0.5:
        out = out.lower()
    if rng.random() < 0.5:
        out = out.rstrip(".!? ")
    return out


def noisify(example: Example, rng: random.Random, p: float = 0.6) -> Example | None:
    """Noisy copy of a romanized example, or None if nothing would change."""
    if example.script != "roman":
        return None
    msgs = [m.model_copy(update={"content": noisify_text(m.content, rng, p)}) if m.role == "user"
            else m for m in example.messages]
    if [m.content for m in msgs] == [m.content for m in example.messages]:
        return None
    return example.model_copy(update={"messages": msgs, "meta": {**example.meta, "noisy": True}})
