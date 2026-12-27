import threading
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import Chunk, RetrievalRequest, SearchHit
from arxiv_scaled.strategies.base import Corpus, PaperCache, merge, pool_size, traced

Matrix = NDArray[np.float32]
Weights = dict[int, float]


class TokenEncoder(Protocol):
    def encode_query(self, text: str) -> Matrix: ...
    def encode_documents(self, texts: Sequence[str]) -> list[Matrix]: ...


class SparseEncoder(Protocol):
    def encode_query(self, text: str) -> Weights: ...
    def encode_documents(self, texts: Sequence[str]) -> list[Weights]: ...


# For each query token, the best match among the document tokens. The sum of these.
def maxsim(query: Matrix, document: Matrix) -> float:
    return float((query @ document.T).max(axis=1).sum()) if len(document) else 0.0


class _Fastembed:
    def __init__(
        self,
        class_name: str,
        model: str,
        cache_dir: str,
        threads: int,
        providers: Sequence[str] = (),
    ) -> None:
        self._class_name = class_name
        self._model = model
        self._options: dict[str, Any] = {
            "cache_dir": cache_dir,
            "threads": threads,
            "providers": list(providers) or None,
        }
        self._loaded: Any = None
        self._lock = threading.Lock()

    def run(self, method: str, texts: list[str]) -> list[Any]:
        with self._lock:
            if self._loaded is None:
                import fastembed

                try:
                    self._loaded = getattr(fastembed, self._class_name)(
                        self._model, **self._options
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    raise ConfigError(
                        f"The model '{self._model}' did not load: {error}",
                        "Check the model name and the network, or remove the stage.",
                    ) from error
            return list(getattr(self._loaded, method)(texts, batch_size=4))


class FastembedTokens:
    def __init__(
        self, model: str, cache_dir: str, threads: int = 1, providers: Sequence[str] = ()
    ) -> None:
        self._model = _Fastembed(
            "LateInteractionTextEmbedding", model, cache_dir, threads, providers
        )

    def encode_query(self, text: str) -> Matrix:
        return np.asarray(self._model.run("query_embed", [text])[0], dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> list[Matrix]:
        rows = self._model.run("embed", list(texts))
        return [np.asarray(row, dtype=np.float32) for row in rows]


class FastembedSparse:
    def __init__(
        self, model: str, cache_dir: str, threads: int = 1, providers: Sequence[str] = ()
    ) -> None:
        self._model = _Fastembed("SparseTextEmbedding", model, cache_dir, threads, providers)

    def _weights(self, method: str, texts: list[str]) -> list[Weights]:
        return [
            dict(zip(row.indices.tolist(), row.values.tolist(), strict=True))
            for row in self._model.run(method, texts)
        ]

    def encode_query(self, text: str) -> Weights:
        return self._weights("query_embed", [text])[0]

    def encode_documents(self, texts: Sequence[str]) -> list[Weights]:
        return self._weights("embed", list(texts))


class LateStrategy:
    """Reranks earlier hits by MaxSim over token vectors."""

    def __init__(self, container: Container, encoder: TokenEncoder) -> None:
        self._container = container
        self._encoder = encoder

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        if not hits:
            return []
        query = self._encoder.encode_query(request.query)
        documents = self._encoder.encode_documents(
            [f"{h.chunk.metadata.title}\n{h.chunk.text}" for h in hits]
        )
        scored = [
            traced(hit, "late", maxsim(query, document) / max(len(query), 1))
            for hit, document in zip(hits, documents, strict=True)
        ]
        return sorted(scored, key=lambda h: (-h.score, h.chunk.chunk_id))


class SpladeStrategy:
    """Learned sparse retrieval. Each paper is encoded once."""

    def __init__(self, container: Container, encoder: SparseEncoder) -> None:
        self._container = container
        self._encoder = encoder
        self._corpus = Corpus(container)
        kind = f"splade:{container.settings.strategies.splade_model}"
        self._cache = PaperCache(container, kind, self._encode)

    def _encode(self, chunks: list[Chunk]) -> list[list[object]]:
        weights = self._encoder.encode_documents([f"{c.metadata.title}\n{c.text}" for c in chunks])
        return [
            [chunk.chunk_id, list(found.items())]
            for chunk, found in zip(chunks, weights, strict=True)
        ]

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        entries, _ = self._cache.refresh()
        query = self._encoder.encode_query(request.query)
        ranked = []
        for arxiv_id, rows in entries.items():
            for chunk_id, pairs in rows:
                score = sum(query.get(index, 0.0) * value for index, value in pairs)
                if score > 0:
                    ranked.append((arxiv_id, chunk_id, score))
        ranked.sort(key=lambda row: (-row[2], row[1]))
        found = self._corpus.hits(ranked, request.filter, pool_size(self._container, request))
        return merge(hits, found, "splade")


def build(container: Container) -> LateStrategy:
    settings = container.settings
    return LateStrategy(
        container,
        FastembedTokens(
            settings.strategies.late_model,
            str(settings.model_cache_dir),
            settings.embed.threads,
            settings.embed.providers,
        ),
    )


def build_splade(container: Container) -> SpladeStrategy:
    settings = container.settings
    return SpladeStrategy(
        container,
        FastembedSparse(
            settings.strategies.splade_model,
            str(settings.model_cache_dir),
            settings.embed.threads,
            settings.embed.providers,
        ),
    )
