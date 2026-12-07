"""Second-stage reranking: re-score (query, passage) pairs with a cross-encoder."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from docmind.retrieval.retriever import ScoredChunk

DEFAULT_RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Multilingual cross-encoder. Scores are raw logits: higher = more relevant."""

    def __init__(
        self, model_name: str = DEFAULT_RERANK_MODEL, max_length: int = 512, batch_size: int = 16
    ):
        import torch
        from sentence_transformers import CrossEncoder  # heavy import, keep lazy

        self.name = model_name
        self._batch_size = batch_size
        # Identity activation: always return raw logits, whatever the model's default is,
        # so the grounding threshold (sigmoid(logit) >= 0.5) means the same for every model.
        self._model = CrossEncoder(
            model_name, device="cpu", max_length=max_length, activation_fn=torch.nn.Identity()
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict(
            [(query, p) for p in passages], batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(s) for s in np.asarray(scores, dtype=np.float64).ravel()]


def rerank(
    reranker: Reranker, query: str, hits: Sequence[ScoredChunk], k: int
) -> list[ScoredChunk]:
    """Re-order `hits` by reranker score (stable for ties) and keep the top `k`."""
    scores = reranker.score(query, [h.chunk.text for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [ScoredChunk(chunk=hits[i].chunk, score=scores[i]) for i in order[:k]]
