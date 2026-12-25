"""Drop near-duplicate context chunks while keeping the original order."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .text import containment, jaccard, shingles, word_count

MODES = ("jaccard", "containment")
KEEP_MODES = ("first", "longest")


@dataclass
class DroppedChunk:
    """A chunk that was removed, and the kept chunk it matched."""

    index: int
    reason: str
    score: float
    matched_index: Optional[int]
    words: int = 0

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "reason": self.reason,
            "score": round(self.score, 4),
            "matched_index": self.matched_index,
            "words": self.words,
        }


@dataclass
class DedupeResult:
    """Kept chunks in original order, plus what was dropped and why."""

    kept: List[str]
    kept_indices: List[int]
    dropped: List[DroppedChunk] = field(default_factory=list)
    threshold: float = 0.8
    mode: str = "jaccard"
    keep: str = "first"
    shingle_size: int = 5

    def report(self) -> dict:
        words_in = sum(word_count(chunk) for chunk in self.kept)
        words_dropped = sum(item.words for item in self.dropped)
        total = words_in + words_dropped
        return {
            "chunks_in": len(self.kept) + len(self.dropped),
            "chunks_out": len(self.kept),
            "dropped": len(self.dropped),
            "words_in": total,
            "words_out": words_in,
            "words_saved": words_dropped,
            "saved_fraction": (words_dropped / total) if total else 0.0,
            "threshold": self.threshold,
            "mode": self.mode,
            "keep": self.keep,
            "shingle_size": self.shingle_size,
        }


def dedupe(
    chunks: Sequence[str],
    threshold: float = 0.8,
    mode: str = "jaccard",
    keep: str = "first",
    shingle_size: int = 5,
) -> DedupeResult:
    """Remove chunks that share a shingle with a kept chunk and score >= threshold.

    A chunk with no shingle in common with anything kept is kept, whatever the
    threshold: at 0.0 there is no score to compare, and silently dropping
    unrelated context is not what this tool is for.

    mode="jaccard":    overlap relative to the union (size-sensitive).
    mode="containment": overlap relative to the smaller chunk (catches a short
                        chunk copied out of a long one).
    keep="first":      earlier chunk wins.
    keep="longest":    longer chunk wins, then output returns to input order.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if keep not in KEEP_MODES:
        raise ValueError(f"keep must be one of {KEEP_MODES}")
    if shingle_size < 1:
        raise ValueError("shingle_size must be >= 1")

    for chunk in chunks:
        if not isinstance(chunk, str):
            raise TypeError("chunks must be strings")

    order = list(range(len(chunks)))
    if keep == "longest":
        # longer first, ties broken by original position
        order.sort(key=lambda i: (-len(chunks[i]), i))

    kept_indices: List[int] = []
    kept_sets: List[frozenset] = []
    dropped: List[DroppedChunk] = []

    for index in order:
        chunk = chunks[index]
        chunk_set = shingles(chunk, shingle_size)
        if not chunk_set:
            dropped.append(
                DroppedChunk(index=index, reason="empty", score=1.0, matched_index=None, words=0)
            )
            continue

        best_score = 0.0
        best_match: Optional[int] = None
        for position, kept_set in enumerate(kept_sets):
            score = (
                jaccard(chunk_set, kept_set)
                if mode == "jaccard"
                else containment(chunk_set, kept_set)
            )
            if score > best_score:
                best_score = score
                best_match = kept_indices[position]

        if best_match is not None and best_score >= threshold:
            dropped.append(
                DroppedChunk(
                    index=index,
                    reason=f"near-duplicate of chunk {best_match}",
                    score=best_score,
                    matched_index=best_match,
                    words=word_count(chunk),
                )
            )
            continue

        kept_indices.append(index)
        kept_sets.append(chunk_set)

    kept_indices.sort()
    result = DedupeResult(
        kept=[chunks[i] for i in kept_indices],
        kept_indices=kept_indices,
        dropped=sorted(dropped, key=lambda item: item.index),
        threshold=threshold,
        mode=mode,
        keep=keep,
        shingle_size=shingle_size,
    )
    return result


def pairwise_overlaps(chunks: Sequence[str], shingle_size: int = 5) -> List[Dict[str, object]]:
    """Every pair above 0.0, for inspecting what a threshold would remove."""
    sets = [shingles(chunk, shingle_size) for chunk in chunks]
    pairs: List[Dict[str, object]] = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            score = jaccard(sets[i], sets[j])
            if score > 0.0:
                pairs.append({"a": i, "b": j, "jaccard": round(score, 4)})
    pairs.sort(key=lambda item: item["jaccard"], reverse=True)  # type: ignore[arg-type]
    return pairs
