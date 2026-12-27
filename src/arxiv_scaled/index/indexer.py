from collections.abc import Sequence
from typing import cast

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import Chunk, Paper
from arxiv_scaled.core.ports import Embedder, LexicalIndex, Vectors
from arxiv_scaled.index.base import VectorBackend


# The title gives a small chunk its subject. Ingest, rebuild, and import must agree on this text.
def embed_chunks(embedder: Embedder, chunks: Sequence[Chunk]) -> Vectors:
    return embedder.embed_documents([f"{c.metadata.title}\n{c.text}" for c in chunks])


class Indexer:
    def __init__(
        self,
        database: Database,
        embedder: Embedder,
        vectors: VectorBackend,
        lexical: LexicalIndex,
    ) -> None:
        self._database = database
        self._embedder = embedder
        self._vectors = vectors
        self._lexical = lexical

    def index(self, paper: Paper, chunks: Sequence[Chunk]) -> int:
        if any(chunk.arxiv_id != paper.arxiv_id for chunk in chunks):
            raise ValueError(f"A chunk does not belong to the paper {paper.arxiv_id}.")
        # Check and embed before the delete, so a failure keeps the old chunks.
        self._vectors.check_compatible()
        vectors = embed_chunks(self._embedder, chunks) if chunks else None
        with self._database.transaction():
            self.delete(paper.arxiv_id)
            if vectors is not None:
                self._vectors.upsert(chunks, vectors)
                self._lexical.upsert(chunks)
        return len(chunks)

    def delete(self, arxiv_id: str) -> None:
        with self._database.transaction():
            self._vectors.delete_paper(arxiv_id)
            self._lexical.delete_paper(arxiv_id)


def build(container: Container) -> Indexer:
    return Indexer(
        container.database(),
        container.embedder(),
        cast(VectorBackend, container.vector_store()),
        container.lexical_index(),
    )
