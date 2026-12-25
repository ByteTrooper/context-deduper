"""Text helpers: normalisation, word shingles and overlap scores."""

from __future__ import annotations

import unicodedata
from typing import FrozenSet, List, Tuple


def _is_word_char(char: str) -> bool:
    """Letters and digits in any script, plus the marks that belong to them.

    A Devanagari or Telugu vowel sign is a combining mark, not a letter, so a
    plain alphanumeric test would cut "नमस्ते" into pieces. Marks stay with the
    character they modify, which keeps a word a word.
    """
    return char.isalnum() or unicodedata.category(char).startswith("M")


def normalize(text: str) -> List[str]:
    """Lowercase word tokens in any script, punctuation dropped.

    Deliberately simple: no stemming and no stop-word removal, so two chunks
    that differ only in stop words still score as similar. Scripts that write
    words without spaces (Chinese, Japanese) still need their own tokeniser.
    """
    tokens: List[str] = []
    current: List[str] = []
    for char in text.lower():
        if _is_word_char(char):
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def shingles(text: str, size: int = 5) -> FrozenSet[Tuple[str, ...]]:
    """Set of overlapping word n-grams.

    A chunk shorter than `size` yields one shingle of its whole token list, so
    short chunks are still comparable.
    """
    if size < 1:
        raise ValueError("shingle size must be >= 1")
    tokens = normalize(text)
    if not tokens:
        return frozenset()
    if len(tokens) < size:
        return frozenset({tuple(tokens)})
    return frozenset(
        tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)
    )


def jaccard(left: FrozenSet, right: FrozenSet) -> float:
    """Overlap relative to the union. 1.0 means identical shingle sets."""
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def containment(left: FrozenSet, right: FrozenSet) -> float:
    """Share of the smaller set found in the larger one.

    This is what catches a short chunk that was copied out of a long one:
    Jaccard punishes the size difference, containment does not.
    """
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def word_count(text: str) -> int:
    return len(text.split())
