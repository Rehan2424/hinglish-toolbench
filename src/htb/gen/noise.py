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

# "phone" style: what a phone keyboard does to romanized Hindi, beyond shortcuts.
# Spelling variants keep a word's meaning, including time words (baje -> beje), so the
# label stays valid. Autocorrect swaps a Hindi word for an English look-alike (aur ->
# our). Chosen from general Hinglish typing habits, not from any test message, so the
# real-user test stays a fair held-out check.
PHONE_VARIANTS: dict[str, list[str]] = {
    "kar": ["ker", "kr"], "karo": ["kero", "kro"], "kardo": ["kerdo", "kr do"],
    "kar do": ["ker do", "krdo"], "karna": ["kerna", "krna"], "karwa": ["kerwa", "krwa"],
    "baje": ["beje", "bje", "baje"], "subah": ["subh", "subha", "subeh"], "shaam": ["sham", "shyam"],
    "paise": ["pese", "pase", "paisa"], "bhej": ["bhj", "bej"], "bhejo": ["bhjo", "bejo"],
    "dena": ["dna", "dena"], "jaldi": ["jaladi", "jldi", "jaldii"], "mujhe": ["muje", "mjhe"],
    "mere": ["mre", "mere"], "kitna": ["ktna", "kitna"], "kaise": ["kese", "kaise"],
    "kaisa": ["kesa", "kasa"], "hai": ["he", "h", "hi"], "aur": ["our", "or", "aur"],
    "bhi": ["bi", "b"], "ka": ["ka", "kaa"], "ki": ["ki", "kii"], "ke": ["ke", "kee"],
    "tak": ["tk", "tak"], "wala": ["vala", "wla"], "wali": ["vali", "wli"],
    "dilana": ["dilna", "dilaana"], "yaad": ["yad", "yaad"], "abhi": ["abi", "abhi"],
    "lagao": ["lgao", "lagado"], "chahiye": ["chaiye", "chahie"], "mausam": ["mosam", "mausam"],
    "batao": ["btao", "batayo"], "please": ["plz", "pls", "plese", "pleas"], "time": ["tym", "tim"],
}
_PHONE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, PHONE_VARIANTS), key=len, reverse=True))
                    + r")\b", re.IGNORECASE)
_PROTECT = re.compile(r"\d|[A-Z][a-z]+")   # numbers and capitalized names stay intact


def _phone_noise(text: str, rng: random.Random, p: float) -> str:
    def swap(m: re.Match) -> str:
        return rng.choice(PHONE_VARIANTS[m.group(0).lower()]) if rng.random() < p else m.group(0)

    words = _PHONE.sub(swap, text).split(" ")
    # run two lowercase words together ("cab book" -> "cabbook"), never names or numbers
    if len(words) > 3 and rng.random() < 0.3:
        i = rng.randrange(len(words) - 1)
        if not (_PROTECT.search(words[i]) or _PROTECT.search(words[i + 1])):
            words[i:i + 2] = [words[i] + words[i + 1]]
    # a stray full stop glued to the next word ("Hey .zomato")
    if len(words) > 2 and rng.random() < 0.3:
        i = rng.randrange(1, len(words))
        words[i] = "." + words[i]
    out = " ".join(words)
    if out and out[-1].isalpha() and rng.random() < 0.15:
        out = out[:-1] + out[-1].upper()   # a stray capital at the end
    return out


def noisify_text(text: str, rng: random.Random, p: float = 0.6, style: str = "chat") -> str:
    """``chat``: shortcuts only (nahi -> nhi). ``phone``: also spelling variants,
    autocorrect look-alikes, words run together and stray full stops."""
    def swap(m: re.Match) -> str:
        if rng.random() > p:
            return m.group(0)
        return rng.choice(SHORTENINGS[m.group(0).lower()])

    out = _phone_noise(text, rng, p) if style == "phone" else text
    out = _WORD.sub(swap, out)
    if rng.random() < 0.5:
        out = out.lower()
    if rng.random() < 0.5:
        out = out.rstrip(".!? ")
    return out


def noisify(example: Example, rng: random.Random, p: float = 0.6,
            style: str = "chat") -> Example | None:
    """Noisy copy of a romanized example, or None if nothing would change."""
    if example.script != "roman":
        return None
    msgs = [m.model_copy(update={"content": noisify_text(m.content, rng, p, style)})
            if m.role == "user" else m for m in example.messages]
    if [m.content for m in msgs] == [m.content for m in example.messages]:
        return None
    meta = {**example.meta, "noisy": True, "noise_style": style}
    return example.model_copy(update={"messages": msgs, "meta": meta})
