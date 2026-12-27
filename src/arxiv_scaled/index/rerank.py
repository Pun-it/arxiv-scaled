import math
import threading
from collections.abc import Callable, Sequence
from typing import Any

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ArxivScaledError
from arxiv_scaled.core.models import SearchHit

# Takes the query and the passages. Returns one score for each passage.
Scorer = Callable[[str, list[str]], list[float]]


class RerankError(ArxivScaledError):
    pass


class IdentityReranker:
    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        return list(hits[:top_k])


class CrossEncoderReranker:
    """score is the sigmoid of the model output. scores.rerank is the raw output."""

    def __init__(self, scorer: Scorer) -> None:
        self._scorer = scorer

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[SearchHit]:
        if not hits:
            return []
        passages = [f"{hit.chunk.metadata.title}\n{hit.chunk.text}" for hit in hits]
        ranked = []
        for hit, raw in zip(hits, self._scorer(query, passages), strict=True):
            clipped = max(-50.0, min(50.0, raw))
            ranked.append(
                hit.model_copy(
                    update={
                        "score": 1 / (1 + math.exp(-clipped)),
                        "scores": hit.scores.model_copy(update={"rerank": raw}),
                    }
                )
            )
        ranked.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return ranked[:top_k]


def fastembed_scorer(
    model: str, cache_dir: str, threads: int = 1, providers: Sequence[str] = ()
) -> Scorer:
    loaded: list[Any] = []
    lock = threading.Lock()

    def score(query: str, passages: list[str]) -> list[float]:
        with lock:
            if not loaded:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                try:
                    loaded.append(
                        TextCrossEncoder(
                            model,
                            cache_dir=cache_dir,
                            threads=threads,
                            providers=list(providers) or None,
                        )
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    raise RerankError(
                        f"The rerank model '{model}' did not load: {error}",
                        "Check the model name and the network, or turn rerank off.",
                    ) from error
            return [float(value) for value in loaded[0].rerank(query, passages, batch_size=8)]

    return score


def build_identity(container: Container) -> IdentityReranker:
    return IdentityReranker()


def build_cross_encoder(container: Container) -> CrossEncoderReranker:
    settings = container.settings
    return CrossEncoderReranker(
        fastembed_scorer(
            settings.retrieval.rerank_model,
            str(settings.model_cache_dir),
            settings.embed.threads,
            settings.embed.providers,
        )
    )
