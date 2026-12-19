"""Verbatim quote verification for scorer outputs.

A quote counts as valid when, after normalisation, it appears as a
substring of the essay text it was quoted from. Normalisation is
Unicode NFKC, case-folding, and collapsing every whitespace run to a
single space. Punctuation is not removed, so a quote that alters
punctuation does not pass.
"""

import unicodedata
from collections.abc import Mapping


def normalize_text(text: str) -> str:
    """Normalise text for quote comparison (see module docstring)."""
    lowered = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(lowered.split())


def quote_is_valid(quote: str, essay_text: str) -> bool:
    """True when ``quote`` appears verbatim in ``essay_text``."""
    normalized_quote = normalize_text(quote or "")
    if not normalized_quote:
        return False
    return normalized_quote in normalize_text(essay_text)


def quote_validity(quotes: Mapping[str, str], essay_text: str) -> dict[str, bool]:
    """Per-criterion quote validity for a {criterion: quote} mapping."""
    return {
        criterion: quote_is_valid(quote, essay_text)
        for criterion, quote in quotes.items()
    }
