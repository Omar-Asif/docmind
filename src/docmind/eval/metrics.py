"""Retrieval metrics over 1-based ranks of the first relevant chunk (None = not retrieved)."""

from collections.abc import Sequence

from docmind.chunking import Chunk
from docmind.eval.golden import GoldenItem, is_relevant

Rank = int | None


def first_relevant_rank(chunks: Sequence[Chunk], item: GoldenItem) -> Rank:
    return next((i for i, c in enumerate(chunks, 1) if is_relevant(c, item)), None)


def hit_at_k(ranks: Sequence[Rank], k: int) -> float:
    """Share of questions with a relevant chunk in the top k."""
    if not ranks:
        return 0.0
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: Sequence[Rank], cutoff: int = 10) -> float:
    """Mean reciprocal rank of the first relevant chunk; 0 when missing or beyond `cutoff`."""
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None and r <= cutoff) / len(ranks)
