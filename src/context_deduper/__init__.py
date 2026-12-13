"""Drop near-duplicate context chunks before prompting."""

from .dedupe import DedupeResult, DroppedChunk, dedupe, pairwise_overlaps
from .text import containment, jaccard, normalize, shingles, word_count

__version__ = "0.1.0"

__all__ = [
    "DedupeResult",
    "DroppedChunk",
    "containment",
    "dedupe",
    "jaccard",
    "normalize",
    "pairwise_overlaps",
    "shingles",
    "word_count",
    "__version__",
]
