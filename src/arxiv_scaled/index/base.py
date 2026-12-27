from collections.abc import Sequence
from typing import Protocol

import numpy as np

from arxiv_scaled.core.errors import StorageError
from arxiv_scaled.core.models import Chunk
from arxiv_scaled.core.ports import Embedder, LexicalIndex, Vectors, VectorStore

REBUILD_ACTION = "Run the index rebuild, or set the embedding model that built the index."


class VectorBackend(VectorStore, Protocol):
    # Raises StorageError when the embedder does not fit the stored vectors.
    def check_compatible(self) -> None: ...
    def stored_model(self) -> tuple[str, int] | None: ...
    # arXiv ID to chunk IDs.
    def chunk_ids(self) -> dict[str, set[str]]: ...
    # Removes all vectors and the model record.
    def reset(self) -> None: ...


class LexicalBackend(LexicalIndex, Protocol):
    def chunk_ids(self) -> dict[str, set[str]]: ...
    def paper_chunks(self, arxiv_id: str) -> list[Chunk]: ...


def check_model(stored: tuple[str, int] | None, embedder: Embedder) -> None:
    if stored is not None and stored != (embedder.model_name, embedder.dimension):
        raise StorageError(
            f"The index was built with model '{stored[0]}' (dimension {stored[1]}), but the "
            f"embedder is '{embedder.model_name}' (dimension {embedder.dimension}).",
            REBUILD_ACTION,
        )


def unit_rows(vectors: Vectors, dimension: int) -> Vectors:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != dimension or not np.isfinite(matrix).all():
        raise StorageError(
            f"The vectors do not have {dimension} finite values in each row.", REBUILD_ACTION
        )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)


def unit_vector(vector: Vectors, dimension: int) -> Vectors:
    row: Vectors = unit_rows(np.asarray(vector).reshape(1, -1), dimension)[0]
    return row


def check_lengths(chunks: Sequence[Chunk], vectors: Vectors) -> None:
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors.")


def group_ids(pairs: Sequence[tuple[str, str]]) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = {}
    for arxiv_id, chunk_id in pairs:
        grouped.setdefault(arxiv_id, set()).add(chunk_id)
    return grouped
