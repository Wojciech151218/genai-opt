"""Syllable counting for haiku validation.

A line is accepted when *some* pronunciation reading reaches the target, so a
word with several dictionary pronunciations (``fire`` = 1 or 2) never causes a
false rejection. Order of evidence for each word:

1. the curated Japanese lexicon below (romaji is absent from English dictionaries),
2. the CMU Pronouncing Dictionary, when the optional ``cmudict`` package is
   installed (all listed pronunciations are kept),
3. a rule based fallback for out-of-vocabulary words.

A line containing a digit cannot be verified and is rejected. The backend that
was used is reported by :data:`SYLLABLE_BACKEND` and should be part of the
evaluation context, because the two backends do not always agree.
"""

from __future__ import annotations

import re
from functools import lru_cache

# Syllables as an English reader would pronounce romaji: every vowel group is one
# syllable and long vowels (o, u) are not doubled. Extend when a new theme needs it.
JAPANESE_LEXICON: dict[str, int] = {
    "hanami": 3,
    "tsukimi": 3,
    "tanabata": 4,
    "matsuri": 3,
    "yuki": 2,
    "kigo": 2,
    "wabi": 2,
    "sabi": 2,
    "basho": 2,
    "sakura": 3,
    "kimono": 3,
    "obon": 2,
    "koi": 2,
    "mochi": 2,
    "shinto": 2,
    "haiku": 2,
    "kyoto": 2,
    "tokyo": 2,
    "fuji": 2,
    "ukiyo": 3,
    "shiki": 2,
    "issa": 2,
    "buson": 2,
    "tsuki": 2,
    "kawa": 2,
}

try:  # optional dependency
    import cmudict as _cmudict
except ImportError:  # pragma: no cover - exercised only without the package
    _cmudict = None

SYLLABLE_BACKEND = "cmudict" if _cmudict is not None else "heuristic"

_NON_LETTER = re.compile(r"[^a-z']")
_VOWEL_GROUP = re.compile(r"[aeiouy]+")
_SPLIT = re.compile(r"[\s\-\u2013\u2014/]+")
_CONSONANT_LE = re.compile(r"[^aeiouy]le$")
_SIBILANT_END = re.compile(r"(?:s|x|z|ch|sh|ce|ge|se|ze)$")
# A vowel pair that is normally pronounced as two syllables.
_HIATUS = re.compile(
    r"(?:[^tcsq]ia|[^tcs]io(?!u)|iu|(?<!p)eo|ua|uo|oe(?=m|t)|(?<!q)ui(?=n|t)|ie(?=t|nc|nt)|ea$|[aeo]ing|[^tcg]ious)"
)


def heuristic_syllables(word: str) -> int:
    """Estimate syllables for an unknown word from its spelling."""
    text = _NON_LETTER.sub("", word.lower()).replace("'", "")
    if not text:
        return 0
    count = len(_VOWEL_GROUP.findall(text)) + len(_HIATUS.findall(text))
    if count > 1:
        if text.endswith("ed") and not text.endswith(("ted", "ded")):
            count -= 1
        elif text.endswith("es") and not _SIBILANT_END.search(text[:-1]):
            count -= 1
        elif text.endswith("e") and not text.endswith("ee") and not _CONSONANT_LE.search(text):
            count -= 1
    return max(count, 1)


@lru_cache(maxsize=1)
def _dictionary() -> dict[str, list[list[str]]]:
    return _cmudict.dict() if _cmudict is not None else {}


def _options(word: str) -> frozenset[int]:
    if word in JAPANESE_LEXICON:
        return frozenset({JAPANESE_LEXICON[word]})
    pronunciations = _dictionary().get(word)
    if pronunciations:
        return frozenset(sum(phone[-1].isdigit() for phone in item) for item in pronunciations)
    if word.endswith("'s") and len(word) > 2:
        base = _options(word[:-2])
        return base | {n + 1 for n in base} if _SIBILANT_END.search(word[:-2]) else base
    return frozenset({heuristic_syllables(word)})


def word_syllable_options(word: str) -> frozenset[int]:
    """All plausible syllable counts for one word, as an English reader says it."""
    cleaned = _NON_LETTER.sub("", word.lower().replace("\u2019", "'")).strip("'")
    return _options(cleaned) if cleaned else frozenset()


def line_syllable_totals(line: str) -> frozenset[int] | None:
    """Every total syllable count the line can have, or ``None`` if unverifiable."""
    if any(char.isdigit() for char in line):
        return None
    totals = {0}
    for token in (t for t in _SPLIT.split(line) if t):
        options = word_syllable_options(token)
        if not options:
            continue
        totals = {total + count for total in totals for count in options}
    return frozenset(totals)


def line_can_have_syllables(line: str, target: int) -> bool:
    """Whether some pronunciation reading of ``line`` has exactly ``target`` syllables."""
    totals = line_syllable_totals(line)
    return totals is not None and target in totals
