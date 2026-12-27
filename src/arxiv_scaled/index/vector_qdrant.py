import threading
import uuid
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import StorageError
from arxiv_scaled.core.models import Chunk, SearchFilter, SearchHit, StageScores
from arxiv_scaled.core.optional import require
from arxiv_scaled.core.ports import Embedder, Vectors
from arxiv_scaled.index.base import check_lengths, check_model, group_ids, unit_rows, unit_vector

_BATCH = 256


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _payload(chunk: Chunk) -> dict[str, Any]:
    meta = chunk.metadata
    return {
        "chunk_id": chunk.chunk_id,
        "arxiv_id": chunk.arxiv_id,
        "ordinal": chunk.ordinal,
        "categories": list(meta.categories),
        "labels": list(meta.labels),
        "authors": [name.casefold() for name in meta.authors],
        "section": chunk.section.casefold(),
        "published": meta.published.timestamp(),
        "chunk": chunk.model_dump_json(),
    }


class QdrantVectorStore:
    """url is a server URL, ":memory:", or a folder for the in-process mode."""

    def __init__(
        self, url: str, collection: str, embedder: Embedder, api_key: str | None = None
    ) -> None:
        client_module = require("qdrant_client", "qdrant")
        self._models = require("qdrant_client.models", "qdrant")
        if url.startswith(("http://", "https://")):
            self._client = client_module.QdrantClient(url=url, api_key=api_key)
        elif url == ":memory:":
            self._client = client_module.QdrantClient(location=url)
        else:
            self._client = client_module.QdrantClient(path=url)
        self._name = collection
        self._meta = f"{collection}__meta"
        self._embedder = embedder
        # The in-process client is not thread-safe.
        self._lock = threading.RLock()

    def _exists(self, name: str) -> bool:
        return bool(self._client.collection_exists(name))

    def stored_model(self) -> tuple[str, int] | None:
        with self._lock:
            if not self._exists(self._meta):
                return None
            points, _ = self._client.scroll(self._meta, limit=1, with_payload=True)
        if not points:
            return None
        return points[0].payload["model"], points[0].payload["dimension"]

    def check_compatible(self) -> None:
        check_model(self.stored_model(), self._embedder)

    def _create(self) -> None:
        m = self._models
        name, dimension = self._embedder.model_name, self._embedder.dimension
        if not self._exists(self._name):
            self._client.create_collection(
                self._name,
                vectors_config=m.VectorParams(size=dimension, distance=m.Distance.COSINE),
            )
        if not self._exists(self._meta):
            self._client.create_collection(
                self._meta, vectors_config=m.VectorParams(size=1, distance=m.Distance.DOT)
            )
        payload = {"model": name, "dimension": dimension}
        self._client.upsert(self._meta, [m.PointStruct(id=1, vector=[1.0], payload=payload)])

    def upsert(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        check_lengths(chunks, vectors)
        if not chunks:
            return
        self.check_compatible()
        matrix = unit_rows(vectors, self._embedder.dimension)
        points = [
            self._models.PointStruct(
                id=_point_id(chunk.chunk_id), vector=vector.tolist(), payload=_payload(chunk)
            )
            for chunk, vector in zip(chunks, matrix, strict=True)
        ]
        with self._lock:
            if self.stored_model() is None:
                self._create()
            for start in range(0, len(points), _BATCH):
                self._client.upsert(self._name, points[start : start + _BATCH])

    def _condition(self, filter: SearchFilter) -> Any:
        m = self._models
        must: list[Any] = []
        for key, values in (
            ("categories", filter.categories),
            ("labels", filter.labels),
            ("arxiv_id", filter.arxiv_ids),
        ):
            if values:
                must.append(m.FieldCondition(key=key, match=m.MatchAny(any=list(values))))
        for key, values in (("authors", filter.authors), ("section", filter.sections)):
            if values:
                should = [
                    m.FieldCondition(key=key, match=m.MatchSubstring(substring=value.casefold()))
                    for value in values
                ]
                must.append(m.Filter(should=should))
        if filter.published_after or filter.published_before:
            after, before = filter.published_after, filter.published_before
            bounds = m.Range(
                gte=after.timestamp() if after else None,
                lte=before.timestamp() if before else None,
            )
            must.append(m.FieldCondition(key="published", range=bounds))
        return m.Filter(must=must) if must else None

    def search(self, vector: Vectors, top_k: int, filter: SearchFilter) -> list[SearchHit]:
        stored = self.stored_model()
        if stored is None:
            return []
        self.check_compatible()
        with self._lock:
            points = self._client.query_points(
                self._name,
                query=unit_vector(vector, stored[1]).tolist(),
                query_filter=self._condition(filter),
                limit=top_k,
                with_payload=True,
            ).points
        return [
            SearchHit(
                chunk=Chunk.model_validate_json(point.payload["chunk"]),
                score=point.score,
                scores=StageScores(dense=point.score),
            )
            for point in points
        ]

    def _paper(self, arxiv_id: str) -> Any:
        m = self._models
        return m.Filter(must=[m.FieldCondition(key="arxiv_id", match=m.MatchValue(value=arxiv_id))])

    def _scroll(self, condition: Any, fields: list[str]) -> Iterator[dict[str, Any]]:
        if not self._exists(self._name):
            return
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._name,
                scroll_filter=condition,
                limit=_BATCH,
                offset=offset,
                with_payload=fields,
            )
            yield from (point.payload for point in points)
            if offset is None:
                return

    def delete_paper(self, arxiv_id: str) -> int:
        with self._lock:
            if not self._exists(self._name):
                return 0
            condition = self._paper(arxiv_id)
            count = self._client.count(self._name, count_filter=condition, exact=True).count
            if count:
                selector = self._models.FilterSelector(filter=condition)
                self._client.delete(self._name, points_selector=selector)
            return int(count)

    def paper_chunks(self, arxiv_id: str) -> list[Chunk]:
        with self._lock:
            payloads = list(self._scroll(self._paper(arxiv_id), ["chunk"]))
        chunks = [Chunk.model_validate_json(payload["chunk"]) for payload in payloads]
        return sorted(chunks, key=lambda chunk: chunk.ordinal)

    def get_vectors(self, chunk_ids: Sequence[str]) -> dict[str, Vectors]:
        with self._lock:
            if not chunk_ids or not self._exists(self._name):
                return {}
            points = self._client.retrieve(
                self._name,
                ids=[_point_id(chunk_id) for chunk_id in chunk_ids],
                with_payload=["chunk_id"],
                with_vectors=True,
            )
        return {p.payload["chunk_id"]: np.asarray(p.vector, dtype=np.float32) for p in points}

    def chunk_ids(self) -> dict[str, set[str]]:
        with self._lock:
            payloads = self._scroll(None, ["arxiv_id", "chunk_id"])
            return group_ids([(p["arxiv_id"], p["chunk_id"]) for p in payloads])

    def count(self) -> int:
        with self._lock:
            if not self._exists(self._name):
                return 0
            return int(self._client.count(self._name, exact=True).count)

    def reset(self) -> None:
        with self._lock:
            for name in (self._name, self._meta):
                if self._exists(name):
                    self._client.delete_collection(name)

    def close(self) -> None:
        self._client.close()


def build(container: Container) -> QdrantVectorStore:
    vector = container.settings.vector
    key = vector.qdrant_api_key.get_secret_value() if vector.qdrant_api_key else None
    try:
        return QdrantVectorStore(
            vector.qdrant_url, vector.collection, container.embedder(), api_key=key
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise StorageError(
            f"Qdrant did not open '{vector.qdrant_url}': {error}",
            "Check ARXIV_SCALED_VECTOR__QDRANT_URL. A local folder allows one process only.",
        ) from error
