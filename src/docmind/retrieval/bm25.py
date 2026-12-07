"""Sparse lexical retrieval with BM25 (Okapi)."""

from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from docmind.textutils import tokenize


class BM25Index:
    def __init__(self) -> None:
        self._ids: list[str] = []
        self._bm25: BM25Okapi | None = None

    def build(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        """(Re)build from the full corpus; rank_bm25 has no incremental add."""
        self._ids = list(ids)
        corpus = [tokenize(t, drop_stopwords=True) for t in texts]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        tokens = tokenize(query, drop_stopwords=True)
        if self._bm25 is None or not tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens))
        top = np.argsort(-scores)[:k]
        return [(self._ids[i], float(scores[i])) for i in top if scores[i] > 0]
