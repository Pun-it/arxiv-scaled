import threading
from collections.abc import Sequence

import numpy as np

from arxiv_scaled.core.models import SearchHit
from arxiv_scaled.core.ports import Embedder, Vectors
from arxiv_scaled.core.taxonomy import load_taxonomy

_PREDICTED = 3


class CategoryPredictor:
    """Compares the query vector with a vector of each category description."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._matrix: Vectors | None = None
        self._lock = threading.Lock()

    # Category code to affinity in (0, 1]. The most likely category has 1.
    def predict(self, query: Vectors) -> dict[str, float]:
        taxonomy = load_taxonomy()
        with self._lock:
            if self._matrix is None:
                texts = [f"{c.name}. {c.description}" for c in taxonomy.values()]
                self._matrix = self._embedder.embed_documents(texts)
        similarity = self._matrix @ query
        codes = list(taxonomy)
        best = np.argsort(-similarity, kind="stable")[:_PREDICTED]
        top = float(similarity[best[0]])
        return {codes[i]: float(similarity[i]) / top for i in best if similarity[i] > 0}


# Raises the score of a hit in a predicted category. No hit is removed or lowered.
def boost_hits(
    hits: Sequence[SearchHit], affinity: dict[str, float], weight: float
) -> list[SearchHit]:
    boosted = []
    for hit in hits:
        meta = hit.chunk.metadata
        match = max((affinity.get(c, 0.0) for c in (*meta.categories, *meta.labels)), default=0.0)
        added = hit.score * weight * match
        boosted.append(
            hit.model_copy(
                update={
                    "score": hit.score + added,
                    "scores": hit.scores.model_copy(update={"class_boost": added}),
                }
            )
        )
    return sorted(boosted, key=lambda h: (-h.score, h.chunk.chunk_id))
