"""Sparse lexical retrieval with BM25 (Okapi)."""

from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from docmind.textutils import tokenize


class BM25Index:
    def __init__(self) -> None:
        # One attribute, swapped atomically: searches run on other threads during a rebuild.
        self._index: tuple[list[str], BM25Okapi] | None = None

    def build(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        """(Re)build from the full corpus; rank_bm25 has no incremental add."""
        corpus = [tokenize(t, drop_stopwords=True) for t in texts]
        self._index = (list(ids), BM25Okapi(corpus)) if corpus else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        tokens = tokenize(query, drop_stopwords=True)
        index = self._index
        if index is None or not tokens:
            return []
        ids, bm25 = index
        scores = np.asarray(bm25.get_scores(tokens))
        top = np.argsort(-scores)[:k]
        return [(ids[i], float(scores[i])) for i in top if scores[i] > 0]
