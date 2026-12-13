"""Text helpers: normalisation, word shingles and overlap scores."""

from __future__ import annotations

import re
from typing import FrozenSet, List, Tuple

_WORD = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> List[str]:
    """Lowercase word tokens, punctuation dropped.

    Deliberately simple: no stemming and no stop-word removal, so two chunks
    that differ only in stop words still score as similar.
    """
    return _WORD.findall(text.lower())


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
