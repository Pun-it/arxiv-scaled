import json
import threading
from collections.abc import Callable, Sequence
from typing import Any

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import (
    Chunk,
    PaperRecord,
    PaperStatus,
    RetrievalRequest,
    SearchFilter,
    SearchHit,
)

_RRF_K = 60


def pool_size(container: Container, request: RetrievalRequest) -> int:
    return min(100, request.top_k * container.settings.strategies.pool_factor)


def traced(hit: SearchHit, stage: str, score: float) -> SearchHit:
    return hit.model_copy(update={"score": score, "trace": (*hit.trace, (stage, score))})


# A source stage adds its ranking to the earlier one by reciprocal rank.
def merge(hits: Sequence[SearchHit], own: Sequence[SearchHit], stage: str) -> list[SearchHit]:
    own = [traced(hit, stage, hit.score) for hit in own]
    if not hits:
        return own
    fused: dict[str, float] = {}
    by_id: dict[str, SearchHit] = {}
    for ranking in (hits, own):
        for rank, hit in enumerate(ranking, start=1):
            key = hit.chunk.chunk_id
            fused[key] = fused.get(key, 0.0) + 1 / (_RRF_K + rank)
            seen = by_id.get(key)
            by_id[key] = (
                hit
                if seen is None
                else seen.model_copy(update={"trace": (*seen.trace, hit.trace[-1])})
            )
    order = sorted(fused, key=lambda key: (-fused[key], key))
    return [by_id[key].model_copy(update={"score": fused[key]}) for key in order]


class Corpus:
    """The indexed papers. The state store lists them and the vector store holds the chunks."""

    def __init__(self, container: Container) -> None:
        self._container = container

    def records(self, filter: SearchFilter = SearchFilter()) -> list[PaperRecord]:
        records = self._container.state().list_papers(
            filter.model_copy(update={"sections": ()}), None
        )
        return [r for r in records if r.status is PaperStatus.INDEXED and r.chunk_count]

    def signatures(self) -> dict[str, str]:
        return {
            r.paper.arxiv_id: f"{r.paper.version}:{r.indexed_at}:{r.chunk_count}"
            for r in self.records()
        }

    def chunks(self, arxiv_id: str) -> list[Chunk]:
        return self._container.vector_store().paper_chunks(arxiv_id)

    # Turns ranked (arXiv ID, chunk ID, score) rows into at most `limit` hits that pass the filter.
    def hits(
        self, ranked: Sequence[tuple[str, str, float]], filter: SearchFilter, limit: int
    ) -> list[SearchHit]:
        loaded: dict[str, dict[str, Chunk]] = {}
        found: list[SearchHit] = []
        for arxiv_id, chunk_id, score in ranked:
            if len(found) >= limit:
                break
            if arxiv_id not in loaded:
                loaded[arxiv_id] = {c.chunk_id: c for c in self.chunks(arxiv_id)}
            chunk = loaded[arxiv_id].get(chunk_id)
            if chunk is not None and filter.matches_chunk(chunk):
                found.append(SearchHit(chunk=chunk, score=score))
        return found


class PaperCache:
    """Derived data for each paper. A refresh computes new and changed papers only."""

    def __init__(
        self, container: Container, kind: str, build: Callable[[list[Chunk]], Any]
    ) -> None:
        self._corpus = Corpus(container)
        self._database = container.database()
        self._kind = kind
        self._build = build
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[str, Any]] = {}
        with self._database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS strategy_cache (kind TEXT NOT NULL, "
                "arxiv_id TEXT NOT NULL, signature TEXT NOT NULL, payload TEXT NOT NULL, "
                "PRIMARY KEY (kind, arxiv_id))"
            )
            rows = connection.execute(
                "SELECT arxiv_id, signature, payload FROM strategy_cache WHERE kind = ?", (kind,)
            ).fetchall()
        self._entries = {row[0]: (row[1], json.loads(row[2])) for row in rows}

    # Returns arXiv ID to payload, and a version that changes when any paper changes.
    def refresh(self) -> tuple[dict[str, Any], int]:
        with self._lock:
            current = self._corpus.signatures()
            for arxiv_id in self._entries.keys() - current.keys():
                del self._entries[arxiv_id]
                with self._database.transaction() as connection:
                    connection.execute(
                        "DELETE FROM strategy_cache WHERE kind = ? AND arxiv_id = ?",
                        (self._kind, arxiv_id),
                    )
            for arxiv_id, signature in current.items():
                if arxiv_id in self._entries and self._entries[arxiv_id][0] == signature:
                    continue
                payload = self._build(self._corpus.chunks(arxiv_id))
                self._entries[arxiv_id] = (signature, payload)
                with self._database.transaction() as connection:
                    connection.execute(
                        "INSERT OR REPLACE INTO strategy_cache VALUES (?, ?, ?, ?)",
                        (self._kind, arxiv_id, signature, json.dumps(payload)),
                    )
            version = hash(tuple(sorted((k, v[0]) for k, v in self._entries.items())))
            return {k: v[1] for k, v in sorted(self._entries.items())}, version
