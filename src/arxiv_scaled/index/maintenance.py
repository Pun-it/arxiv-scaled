import base64
import gzip
import json
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.errors import StorageError
from arxiv_scaled.core.models import Chunk, ConsistencyReport, DuplicatePair, IndexStats
from arxiv_scaled.core.ports import Embedder, Vectors
from arxiv_scaled.index.base import LexicalBackend, VectorBackend
from arxiv_scaled.index.indexer import embed_chunks

_FORMAT = "arxiv-scaled-snapshot"
_VERSION = 1
_MAX_LINE = 1_000_000
_MAX_BYTES = 4_000_000_000
_BLOCK = 512

Record = tuple[Chunk, Vectors]


class Maintenance:
    def __init__(
        self,
        database: Database,
        embedder: Embedder,
        vectors: VectorBackend,
        lexical: LexicalBackend,
        backend: str,
        duplicate_threshold: float = 0.95,
    ) -> None:
        self._database = database
        self._embedder = embedder
        self._vectors = vectors
        self._lexical = lexical
        self._backend = backend
        self._threshold = duplicate_threshold

    def stats(self) -> IndexStats:
        stored = self._vectors.stored_model()
        return IndexStats(
            papers=len(self._vectors.chunk_ids().keys() | self._lexical.chunk_ids().keys()),
            vector_chunks=self._vectors.count(),
            lexical_chunks=self._lexical.count(),
            vector_backend=self._backend,
            model=stored[0] if stored else None,
            dimension=stored[1] if stored else None,
        )

    def check(self) -> ConsistencyReport:
        dense = {i for ids in self._vectors.chunk_ids().values() for i in ids}
        lexical = {i for ids in self._lexical.chunk_ids().values() for i in ids}
        return ConsistencyReport(
            missing_in_vector=tuple(sorted(lexical - dense)),
            missing_in_lexical=tuple(sorted(dense - lexical)),
        )

    # A chunk that only one index has survives, so a rebuild repairs and never loses.
    def _union(self, arxiv_id: str) -> list[Chunk]:
        chunks = {c.chunk_id: c for c in self._vectors.paper_chunks(arxiv_id)}
        chunks.update((c.chunk_id, c) for c in self._lexical.paper_chunks(arxiv_id))
        return sorted(chunks.values(), key=lambda c: c.ordinal)

    def _write(self, arxiv_id: str, chunks: list[Chunk], vectors: Vectors) -> None:
        with self._database.transaction():
            self._vectors.delete_paper(arxiv_id)
            self._lexical.delete_paper(arxiv_id)
            self._vectors.upsert(chunks, vectors)
            self._lexical.upsert(chunks)

    def rebuild(self) -> int:
        vector_ids = self._vectors.chunk_ids()
        lexical_ids = self._lexical.chunk_ids()
        stored = self._vectors.stored_model()
        model = (self._embedder.model_name, self._embedder.dimension)
        if stored is not None and stored != model:
            # Save chunks that only the old vectors hold before the reset.
            with self._database.transaction():
                for arxiv_id, ids in vector_ids.items():
                    if ids - lexical_ids.get(arxiv_id, set()):
                        self._lexical.upsert(self._vectors.paper_chunks(arxiv_id))
            self._vectors.reset()
        total = 0
        for arxiv_id in sorted(vector_ids.keys() | lexical_ids.keys()):
            chunks = self._union(arxiv_id)
            self._write(arxiv_id, chunks, embed_chunks(self._embedder, chunks))
            total += len(chunks)
        return total

    def export_snapshot(self, path: Path) -> int:
        self._vectors.check_compatible()
        stored = self._vectors.stored_model()
        if stored is None:
            raise StorageError("The index is empty.", "Ingest papers before an export.")
        ids = self._vectors.chunk_ids()
        total = sum(len(chunk_ids) for chunk_ids in ids.values())
        header = {
            "format": _FORMAT,
            "version": _VERSION,
            "model": stored[0],
            "dimension": stored[1],
            "chunks": total,
        }
        partial = path.with_name(f"{path.name}.partial")
        with gzip.open(partial, "wt", encoding="utf-8", newline="\n") as file:
            file.write(json.dumps(header) + "\n")
            for arxiv_id in sorted(ids):
                chunks = self._vectors.paper_chunks(arxiv_id)
                vectors = self._vectors.get_vectors([c.chunk_id for c in chunks])
                for chunk in chunks:
                    line = {
                        "chunk": chunk.model_dump(mode="json"),
                        "vector": base64.b64encode(vectors[chunk.chunk_id].tobytes()).decode(),
                    }
                    file.write(json.dumps(line) + "\n")
        partial.replace(path)
        return total

    def _lines(self, path: Path) -> Iterator[bytes]:
        size = 0
        with gzip.open(path, "rb") as file:
            while line := file.readline(_MAX_LINE + 1):
                size += len(line)
                if len(line) > _MAX_LINE or size > _MAX_BYTES:
                    raise ValueError("the file or one line is too large")
                yield line

    # Yields the records of one paper at a time. Raises StorageError at the first fault.
    def _read(self, path: Path) -> Iterator[list[Record]]:
        line_number = 0
        try:
            lines = self._lines(path)
            header = json.loads(next(lines, b"").decode("utf-8"))
            line_number = 1
            if (header["format"], header["version"]) != (_FORMAT, _VERSION):
                raise ValueError("it is not an arxiv-scaled snapshot of version 1")
            model = (self._embedder.model_name, self._embedder.dimension)
            if (header["model"], header["dimension"]) != model:
                raise ValueError(f"it was made with model '{header['model']}', not '{model[0]}'")
            done: set[str] = set()
            seen: set[str] = set()
            paper: list[Record] = []
            for line_number, line in enumerate(lines, start=2):  # noqa: B007
                record = json.loads(line.decode("utf-8"))
                chunk = Chunk.model_validate(record["chunk"])
                raw = base64.b64decode(record["vector"], validate=True)
                vector = np.frombuffer(raw, dtype=np.float32)
                if vector.shape != (model[1],) or not np.isfinite(vector).all():
                    raise ValueError("the vector has a wrong size or a value that is not finite")
                if chunk.chunk_id in seen or chunk.arxiv_id in done:
                    raise ValueError("a chunk is repeated or out of order")
                if not chunk.chunk_id.startswith(f"{chunk.arxiv_id}v{chunk.version}:"):
                    raise ValueError("the chunk ID does not agree with the paper ID")
                seen.add(chunk.chunk_id)
                if paper and paper[0][0].arxiv_id != chunk.arxiv_id:
                    done.add(paper[0][0].arxiv_id)
                    yield paper
                    paper = []
                paper.append((chunk, vector))
            if len(seen) != header["chunks"]:
                raise ValueError("the number of chunks does not agree with the header")
            if paper:
                yield paper
        except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError) as error:
            raise StorageError(
                f"The snapshot '{path}' is not valid at line {line_number}: {error}",
                "Export the snapshot again with the same embedding model.",
            ) from error

    def import_snapshot(self, path: Path) -> int:
        self._vectors.check_compatible()
        for _ in self._read(path):
            pass
        total = 0
        for records in self._read(path):
            chunks = [chunk for chunk, _ in records]
            self._write(chunks[0].arxiv_id, chunks, np.vstack([v for _, v in records]))
            total += len(chunks)
        return total

    def duplicates(self, threshold: float | None = None) -> list[DuplicatePair]:
        limit = self._threshold if threshold is None else threshold
        papers, centers = [], []
        for arxiv_id, ids in sorted(self._vectors.chunk_ids().items()):
            center = np.mean(list(self._vectors.get_vectors(sorted(ids)).values()), axis=0)
            papers.append(arxiv_id)
            centers.append(center / (np.linalg.norm(center) or 1))
        if not papers:
            return []
        matrix = np.vstack(centers)
        pairs = []
        for start in range(0, len(papers), _BLOCK):
            similarity = matrix[start : start + _BLOCK] @ matrix.T
            for row, column in zip(*np.nonzero(similarity >= limit), strict=True):
                first = start + int(row)
                if first < column:
                    value = float(similarity[row, column])
                    pairs.append(
                        DuplicatePair(first=papers[first], second=papers[column], similarity=value)
                    )
        return sorted(pairs, key=lambda p: (-p.similarity, p.first, p.second))


def build(container: Container) -> Maintenance:
    return Maintenance(
        container.database(),
        container.embedder(),
        cast(VectorBackend, container.vector_store()),
        cast(LexicalBackend, container.lexical_index()),
        container.settings.vector.backend,
        container.settings.retrieval.duplicate_threshold,
    )
