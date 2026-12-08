"""Deterministic, dependency-free document language detection.

Priority at ingest time is: an explicitly configured locale wins, then the
detected document language, then the safe ``en`` fallback. Detection is a
bounded stopword-frequency vote over the languages this deployment actually
serves (Dutch, English, French, German) — deliberately not a probabilistic
model, so the same bytes always yield the same language and retrieval
language filters stay reproducible.
"""

from __future__ import annotations

import re
from typing import Final

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_MAX_SAMPLE_CHARACTERS: Final = 20_000
_MIN_WORDS: Final = 8
_MIN_HITS: Final = 3
# The winner needs a real margin over the runner-up; near-ties (heavily
# code-mixed or too-short content) stay undetected rather than guessed.
_MIN_LEAD_RATIO: Final = 1.3

# High-frequency function words, restricted to forms that are distinctive for
# each language (shared words like "in"/"is"/"was" are deliberately absent).
_STOPWORDS: Final[dict[str, frozenset[str]]] = {
    "nl": frozenset(
        {
            "de",
            "het",
            "een",
            "en",
            "van",
            "dat",
            "die",
            "niet",
            "met",
            "voor",
            "zijn",
            "wordt",
            "worden",
            "deze",
            "onze",
            "naar",
            "ook",
            "maar",
            "bij",
            "uit",
            "over",
            "hebben",
            "moet",
            "kunnen",
            "werd",
            "geen",
            "wel",
            "altijd",
            "tussen",
        }
    ),
    "en": frozenset(
        {
            "the",
            "and",
            "that",
            "this",
            "with",
            "for",
            "are",
            "not",
            "from",
            "have",
            "has",
            "will",
            "would",
            "which",
            "their",
            "they",
            "them",
            "there",
            "been",
            "being",
            "when",
            "where",
            "what",
            "should",
            "could",
            "must",
            "because",
        }
    ),
    "fr": frozenset(
        {
            "le",
            "la",
            "les",
            "des",
            "une",
            "dans",
            "est",
            "sont",
            "pas",
            "pour",
            "avec",
            "qui",
            "que",
            "sur",
            "ce",
            "cette",
            "nous",
            "vous",
            "ils",
            "elles",
            "leur",
            "être",
            "avoir",
            "fait",
            "plus",
            "sans",
            "mais",
            "donc",
            "aussi",
            "comme",
        }
    ),
    "de": frozenset(
        {
            "der",
            "die",
            "das",
            "und",
            "ein",
            "eine",
            "nicht",
            "mit",
            "für",
            "sind",
            "ist",
            "von",
            "dem",
            "den",
            "auch",
            "auf",
            "werden",
            "wird",
            "wurde",
            "sich",
            "nach",
            "über",
            "durch",
            "beim",
            "einer",
            "eines",
            "ihre",
            "kann",
            "muss",
        }
    ),
}

_LANGUAGE_TAG = re.compile(r"^([a-z]{2,3})(?:[-_][a-z0-9]{2,8})*$", re.IGNORECASE)


def normalize_language_tag(value: str) -> str | None:
    """Reduce a locale tag like ``nl-BE``/``EN_us`` to its lowercase primary subtag."""

    match = _LANGUAGE_TAG.fullmatch(value.strip())
    if match is None:
        return None
    return match.group(1).lower()


def detect_language(text: str) -> str | None:
    """Return the dominant supported language of ``text``, or ``None`` if unclear."""

    words = _WORD.findall(text[:_MAX_SAMPLE_CHARACTERS].casefold())
    if len(words) < _MIN_WORDS:
        return None
    scores = {
        language: sum(1 for word in words if word in stopwords)
        for language, stopwords in _STOPWORDS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_language, best_score = ranked[0]
    runner_up_score = ranked[1][1]
    if best_score < _MIN_HITS:
        return None
    if runner_up_score and best_score / runner_up_score < _MIN_LEAD_RATIO:
        return None
    return best_language


# The languages the deterministic detector can tell apart (plus the fallback):
# what the Control Plane offers as language filters.
SUPPORTED_LANGUAGES: Final[frozenset[str]] = frozenset(_STOPWORDS) | {"en"}


def resolve_document_language(*, explicit_locale: str | None, text: str) -> str:
    """Apply the explicit > detected > fallback priority for one document."""

    if explicit_locale:
        normalized = normalize_language_tag(explicit_locale)
        if normalized is not None:
            return normalized
    return detect_language(text) or "en"


__all__ = [
    "SUPPORTED_LANGUAGES",
    "detect_language",
    "normalize_language_tag",
    "resolve_document_language",
]
