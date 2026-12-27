from collections.abc import Sequence

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import Chunk, SearchFilter, SearchHit, StageScores
from arxiv_scaled.core.ports import Embedder, Vectors
from arxiv_scaled.index.base import check_lengths, check_model, group_ids, unit_rows, unit_vector
from arxiv_scaled.index.filters import sql_row, to_sql

_BATCH = 2048


class SqliteVectorStore:
    """Exact cosine search. Only one batch of vectors is in memory at a time."""

    def __init__(self, database: Database, embedder: Embedder, batch_size: int = _BATCH) -> None:
        self._database = database
        self._embedder = embedder
        self._batch_size = batch_size
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS vector_chunks ("
                "chunk_id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL, arxiv_id TEXT NOT NULL, "
                "categories TEXT NOT NULL, labels TEXT NOT NULL, authors TEXT NOT NULL, "
                "section TEXT NOT NULL, published REAL NOT NULL, payload TEXT NOT NULL, "
                "vector BLOB NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS vector_chunks_paper ON vector_chunks (arxiv_id)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS vector_model (name TEXT NOT NULL, dimension INTEGER)"
            )

    def stored_model(self) -> tuple[str, int] | None:
        with self._database.read() as connection:
            row = connection.execute("SELECT name, dimension FROM vector_model").fetchone()
        return None if row is None else (row[0], row[1])

    def check_compatible(self) -> None:
        check_model(self.stored_model(), self._embedder)

    def upsert(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        check_lengths(chunks, vectors)
        if not chunks:
            return
        self.check_compatible()
        matrix = unit_rows(vectors, self._embedder.dimension)
        rows = [
            (c.chunk_id, c.ordinal, *sql_row(c), c.model_dump_json(), vector.tobytes())
            for c, vector in zip(chunks, matrix, strict=True)
        ]
        with self._database.transaction() as connection:
            if self.stored_model() is None:
                connection.execute(
                    "INSERT INTO vector_model VALUES (?, ?)",
                    (self._embedder.model_name, self._embedder.dimension),
                )
            connection.executemany(
                "INSERT OR REPLACE INTO vector_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
            )

    def delete_paper(self, arxiv_id: str) -> int:
        with self._database.transaction() as connection:
            return connection.execute(
                "DELETE FROM vector_chunks WHERE arxiv_id = ?", (arxiv_id,)
            ).rowcount

    def search(self, vector: Vectors, top_k: int, filter: SearchFilter) -> list[SearchHit]:
        stored = self.stored_model()
        if stored is None:
            return []
        self.check_compatible()
        query = unit_vector(vector, stored[1])
        where, params = to_sql(filter)
        ids = np.empty(0, dtype=object)
        scores = np.empty(0, dtype=np.float32)
        with self._database.read() as connection:
            cursor = connection.execute(
                f"SELECT chunk_id, vector FROM vector_chunks WHERE {where}",  # noqa: S608
                params,
            )
            while rows := cursor.fetchmany(self._batch_size):
                matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype=np.float32)
                ids = np.concatenate([ids, np.array([row[0] for row in rows], dtype=object)])
                scores = np.concatenate([scores, matrix.reshape(len(rows), -1) @ query])
                if len(ids) > top_k:
                    keep = np.argpartition(-scores, top_k - 1)[:top_k]
                    ids, scores = ids[keep], scores[keep]
            ranked = sorted(zip(ids, scores.tolist(), strict=True), key=lambda p: (-p[1], p[0]))
            payloads = {
                chunk_id: connection.execute(
                    "SELECT payload FROM vector_chunks WHERE chunk_id = ?", (chunk_id,)
                ).fetchone()[0]
                for chunk_id, _ in ranked
            }
        return [
            SearchHit(
                chunk=Chunk.model_validate_json(payloads[chunk_id]),
                score=score,
                scores=StageScores(dense=score),
            )
            for chunk_id, score in ranked
        ]

    def paper_chunks(self, arxiv_id: str) -> list[Chunk]:
        with self._database.read() as connection:
            rows = connection.execute(
                "SELECT payload FROM vector_chunks WHERE arxiv_id = ? ORDER BY ordinal", (arxiv_id,)
            ).fetchall()
        return [Chunk.model_validate_json(row[0]) for row in rows]

    def get_vectors(self, chunk_ids: Sequence[str]) -> dict[str, Vectors]:
        found: dict[str, Vectors] = {}
        with self._database.read() as connection:
            for chunk_id in chunk_ids:
                row = connection.execute(
                    "SELECT vector FROM vector_chunks WHERE chunk_id = ?", (chunk_id,)
                ).fetchone()
                if row is not None:
                    found[chunk_id] = np.frombuffer(row[0], dtype=np.float32).copy()
        return found

    def chunk_ids(self) -> dict[str, set[str]]:
        with self._database.read() as connection:
            rows = connection.execute("SELECT arxiv_id, chunk_id FROM vector_chunks").fetchall()
        return group_ids([(row[0], row[1]) for row in rows])

    def count(self) -> int:
        with self._database.read() as connection:
            return int(connection.execute("SELECT count(*) FROM vector_chunks").fetchone()[0])

    def reset(self) -> None:
        with self._database.transaction() as connection:
            connection.execute("DELETE FROM vector_chunks")
            connection.execute("DELETE FROM vector_model")


def build(container: Container) -> SqliteVectorStore:
    return SqliteVectorStore(container.database(), container.embedder())
