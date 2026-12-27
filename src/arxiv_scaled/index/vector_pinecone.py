from collections.abc import Sequence
from typing import Any

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import Chunk, SearchFilter, SearchHit, StageScores
from arxiv_scaled.core.optional import require
from arxiv_scaled.core.ports import Embedder, Vectors
from arxiv_scaled.index.base import check_lengths, check_model, group_ids, unit_rows, unit_vector

_BATCH = 100


def _metadata(chunk: Chunk) -> dict[str, Any]:
    meta = chunk.metadata
    return {
        "arxiv_id": chunk.arxiv_id,
        "categories": list(meta.categories),
        "labels": list(meta.labels),
        "authors": [name.casefold() for name in meta.authors],
        "section": chunk.section.casefold(),
        "published": meta.published.timestamp(),
        "chunk": chunk.model_dump_json(),
    }


class PineconeVectorStore:
    """Pinecone has no substring filter. A local name list turns a substring into exact names."""

    def __init__(
        self,
        client: Any,
        spec: Any,
        collection: str,
        embedder: Embedder,
        database: Database,
    ) -> None:
        self._client = client
        self._spec = spec
        # Pinecone index names allow lowercase letters, digits, and hyphens.
        self._index_name = collection.lower().replace("_", "-")
        self._namespace = "chunks"
        self._meta_namespace = "meta"
        self._embedder = embedder
        self._database = database
        self._index: Any = None
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS vector_pinecone_names ("
                "kind TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (kind, value))"
            )

    def _open(self, create: bool = False) -> Any:
        if self._index is None:
            if self._index_name not in self._client.list_indexes().names():
                if not create:
                    return None
                self._client.create_index(
                    name=self._index_name,
                    dimension=self._embedder.dimension,
                    metric="cosine",
                    spec=self._spec,
                )
            self._index = self._client.Index(self._index_name)
        return self._index

    def stored_model(self) -> tuple[str, int] | None:
        index = self._open()
        if index is None:
            return None
        record = index.fetch(ids=["model"], namespace=self._meta_namespace).vectors.get("model")
        if record is None:
            return None
        return record.metadata["model"], int(record.metadata["dimension"])

    def check_compatible(self) -> None:
        check_model(self.stored_model(), self._embedder)

    def upsert(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        check_lengths(chunks, vectors)
        if not chunks:
            return
        self.check_compatible()
        matrix = unit_rows(vectors, self._embedder.dimension)
        index = self._open(create=True)
        if self.stored_model() is None:
            # Pinecone rejects a zero vector.
            marker = [1.0] + [0.0] * (self._embedder.dimension - 1)
            record = {
                "id": "model",
                "values": marker,
                "metadata": {
                    "model": self._embedder.model_name,
                    "dimension": self._embedder.dimension,
                },
            }
            index.upsert(vectors=[record], namespace=self._meta_namespace)
        names = [("authors", n.casefold()) for c in chunks for n in c.metadata.authors]
        names += [("section", c.section.casefold()) for c in chunks]
        with self._database.transaction() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO vector_pinecone_names VALUES (?, ?)", names
            )
        records = [
            {"id": c.chunk_id, "values": v.tolist(), "metadata": _metadata(c)}
            for c, v in zip(chunks, matrix, strict=True)
        ]
        for start in range(0, len(records), _BATCH):
            index.upsert(vectors=records[start : start + _BATCH], namespace=self._namespace)

    def _expand(self, kind: str, needles: Sequence[str]) -> list[str]:
        clause = " OR ".join(["instr(value, ?) > 0"] * len(needles))
        with self._database.read() as connection:
            rows = connection.execute(
                f"SELECT value FROM vector_pinecone_names WHERE kind = ? AND ({clause})",  # noqa: S608
                (kind, *(needle.casefold() for needle in needles)),
            ).fetchall()
        return [row[0] for row in rows]

    # None means that no stored record can match.
    def _condition(self, filter: SearchFilter) -> dict[str, Any] | None:
        condition: dict[str, Any] = {}
        for key, values in (
            ("categories", filter.categories),
            ("labels", filter.labels),
            ("arxiv_id", filter.arxiv_ids),
        ):
            if values:
                condition[key] = {"$in": list(values)}
        for key, needles in (("authors", filter.authors), ("section", filter.sections)):
            if needles:
                names = self._expand(key, needles)
                if not names:
                    return None
                condition[key] = {"$in": names}
        bounds = {}
        if filter.published_after:
            bounds["$gte"] = filter.published_after.timestamp()
        if filter.published_before:
            bounds["$lte"] = filter.published_before.timestamp()
        if bounds:
            condition["published"] = bounds
        return condition

    def search(self, vector: Vectors, top_k: int, filter: SearchFilter) -> list[SearchHit]:
        stored = self.stored_model()
        if stored is None:
            return []
        self.check_compatible()
        condition = self._condition(filter)
        if condition is None:
            return []
        matches = (
            self._open()
            .query(
                vector=unit_vector(vector, stored[1]).tolist(),
                top_k=top_k,
                namespace=self._namespace,
                filter=condition or None,
                include_metadata=True,
            )
            .matches
        )
        return [
            SearchHit(
                chunk=Chunk.model_validate_json(match.metadata["chunk"]),
                score=match.score,
                scores=StageScores(dense=match.score),
            )
            for match in matches
        ]

    def _list(self, prefix: str | None = None) -> list[str]:
        index = self._open()
        if index is None:
            return []
        pages = index.list(prefix=prefix, namespace=self._namespace)
        return [item.id for page in pages for item in page.vectors]

    def _fetch(self, ids: Sequence[str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        index = self._open()
        if index is None:
            return found
        for start in range(0, len(ids), _BATCH):
            batch = list(ids[start : start + _BATCH])
            found.update(index.fetch(ids=batch, namespace=self._namespace).vectors)
        return found

    def delete_paper(self, arxiv_id: str) -> int:
        ids = self._list(prefix=f"{arxiv_id}v")
        for start in range(0, len(ids), 1000):
            self._open().delete(ids=ids[start : start + 1000], namespace=self._namespace)
        return len(ids)

    def paper_chunks(self, arxiv_id: str) -> list[Chunk]:
        records = self._fetch(self._list(prefix=f"{arxiv_id}v")).values()
        chunks = [Chunk.model_validate_json(record.metadata["chunk"]) for record in records]
        return sorted(chunks, key=lambda chunk: chunk.ordinal)

    def get_vectors(self, chunk_ids: Sequence[str]) -> dict[str, Vectors]:
        return {
            chunk_id: np.asarray(record.values, dtype=np.float32)
            for chunk_id, record in self._fetch(chunk_ids).items()
        }

    def chunk_ids(self) -> dict[str, set[str]]:
        # A chunk ID starts with "<arxiv_id>v<version>:".
        return group_ids([(i.split(":")[0].rsplit("v", 1)[0], i) for i in self._list()])

    def count(self) -> int:
        index = self._open()
        if index is None:
            return 0
        namespace = index.describe_index_stats().namespaces.get(self._namespace)
        return 0 if namespace is None else int(namespace.vector_count)

    # The dimension of a Pinecone index cannot change, so the index is deleted.
    def reset(self) -> None:
        if self._open() is not None:
            self._client.delete_index(self._index_name)
            self._index = None
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM vector_pinecone_names")


def build(container: Container) -> PineconeVectorStore:
    pinecone = require("pinecone", "pinecone")
    vector = container.settings.vector
    if not vector.pinecone_api_key or not vector.pinecone_api_key.get_secret_value():
        raise ConfigError(
            "The Pinecone backend has no API key.",
            "Set ARXIV_SCALED_VECTOR__PINECONE_API_KEY, or use the sqlite backend.",
        )
    return PineconeVectorStore(
        pinecone.Pinecone(api_key=vector.pinecone_api_key.get_secret_value()),
        pinecone.ServerlessSpec(cloud=vector.pinecone_cloud, region=vector.pinecone_region),
        vector.collection,
        container.embedder(),
        container.database(),
    )
