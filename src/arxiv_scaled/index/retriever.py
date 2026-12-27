from collections.abc import Sequence

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError, NotFoundError
from arxiv_scaled.core.models import RetrievalRequest, SearchFilter, SearchHit, StageScores
from arxiv_scaled.core.ports import Embedder, LexicalIndex, VectorStore
from arxiv_scaled.core.settings import RetrievalSettings
from arxiv_scaled.index.classes import CategoryPredictor, boost_hits
from arxiv_scaled.index.filters import FilterError, merge_filters, parse_query
from arxiv_scaled.index.fusion import reciprocal_rank_fusion, select, weighted_fusion


# Joins two pieces of one paper and writes their shared overlap once.
def join_text(first: str, second: str) -> str:
    for size in range(min(len(first), len(second)), 19, -1):
        if first.endswith(second[:size]):
            return first + second[size:]
    return f"{first}\n{second}"


class HybridRetriever:
    def __init__(
        self,
        settings: RetrievalSettings,
        embedder: Embedder,
        vectors: VectorStore,
        lexical: LexicalIndex,
        container: Container,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._vectors = vectors
        self._lexical = lexical
        # The reranker is built only when a request needs it.
        self._container = container
        self._predictor = CategoryPredictor(embedder)

    def retrieve(self, request: RetrievalRequest) -> list[SearchHit]:
        settings, options = self._settings, request.options
        use_dense = settings.dense if options.dense is None else options.dense
        use_lexical = settings.lexical if options.lexical is None else options.lexical
        if not (use_dense or use_lexical):
            raise ConfigError(
                "Dense search and lexical search are both off.", "Turn on at least one of them."
            )
        query, parsed = parse_query(request.query)
        if not query:
            raise FilterError("The query has filters only.", "Add one or more search words.")
        filter = merge_filters(request.filter, parsed)
        limit = max(options.candidates or settings.candidates, request.top_k)
        class_aware = settings.class_aware if options.class_aware is None else options.class_aware

        dense: list[SearchHit] = []
        query_vector = None
        if use_dense or class_aware:
            query_vector = self._embedder.embed_query(query)
        if use_dense and query_vector is not None:
            dense = self._vectors.search(query_vector, limit, filter)
        lexical = self._lexical.search(query, limit, filter) if use_lexical else []
        hits = self._fuse(dense, lexical)

        if settings.rerank if options.rerank is None else options.rerank:
            hits = self._container.reranker().rerank(query, hits[:limit], limit)
        if class_aware and hits and query_vector is not None:
            affinity = self._predictor.predict(query_vector)
            hits = boost_hits(hits, affinity, settings.class_boost)

        use_mmr = settings.mmr if options.mmr is None else options.mmr
        by_id = {hit.chunk.chunk_id: hit for hit in hits}
        order = select(
            {key: hit.score for key, hit in by_id.items()},
            {key: hit.chunk.arxiv_id for key, hit in by_id.items()},
            request.top_k,
            settings.max_per_paper,
            settings.mmr_lambda if use_mmr else None,
            self._vectors.get_vectors(list(by_id)) if use_mmr and by_id else None,
        )
        return self._expand([by_id[key] for key in order])

    def _fuse(self, dense: list[SearchHit], lexical: list[SearchHit]) -> list[SearchHit]:
        first = {hit.chunk.chunk_id: hit for hit in dense}
        second = {hit.chunk.chunk_id: hit for hit in lexical}
        if self._settings.fusion == "rrf":
            fused = reciprocal_rank_fusion([list(first), list(second)], self._settings.rrf_k)
        else:
            fused = weighted_fusion(
                {key: hit.score for key, hit in first.items()},
                {key: hit.score for key, hit in second.items()},
                self._settings.dense_weight,
            )
        hits = [
            SearchHit(
                chunk=(first.get(key) or second[key]).chunk,
                score=score,
                scores=StageScores(
                    dense=first[key].score if key in first else None,
                    lexical=second[key].score if key in second else None,
                    fused=score,
                ),
            )
            for key, score in fused.items()
        ]
        return sorted(hits, key=lambda h: (-h.score, h.chunk.chunk_id))

    # Adds the text of neighbor chunks. A neighbor that is a hit itself is not added.
    def _expand(self, hits: list[SearchHit]) -> list[SearchHit]:
        width = self._settings.expand_neighbors
        if not width:
            return hits
        taken = {hit.chunk.chunk_id for hit in hits}
        expanded = []
        for hit in hits:
            chunk = hit.chunk
            near = {c.ordinal: c for c in self._vectors.paper_chunks(chunk.arxiv_id)}
            text = chunk.text
            for step in (-1, 1):
                for distance in range(1, width + 1):
                    other = near.get(chunk.ordinal + step * distance)
                    if other is None or other.chunk_id in taken:
                        break
                    taken.add(other.chunk_id)
                    pair = (other.text, text) if step < 0 else (text, other.text)
                    text = join_text(*pair)
            expanded.append(
                hit.model_copy(update={"chunk": chunk.model_copy(update={"text": text})})
            )
        return expanded

    def similar(
        self, arxiv_id: str, top_k: int = 8, filter: SearchFilter = SearchFilter()
    ) -> list[SearchHit]:
        chunks = self._vectors.paper_chunks(arxiv_id)
        vectors = list(self._vectors.get_vectors([c.chunk_id for c in chunks]).values())
        if not vectors:
            raise NotFoundError(
                f"The paper {arxiv_id} is not in the index.", "Ingest the paper first."
            )
        center = np.mean(vectors, axis=0)
        center /= np.linalg.norm(center) or 1
        limit = top_k * 5 + len(chunks)
        while True:
            hits = self._vectors.search(center, limit, filter)
            found = best_per_paper(hits, exclude=arxiv_id)
            if len(found) >= top_k or len(hits) < limit:
                return found[:top_k]
            limit *= 4


def best_per_paper(hits: Sequence[SearchHit], exclude: str) -> list[SearchHit]:
    best: dict[str, SearchHit] = {}
    for hit in hits:
        if hit.chunk.arxiv_id != exclude:
            best.setdefault(hit.chunk.arxiv_id, hit)
    return list(best.values())


def build(container: Container) -> HybridRetriever:
    return HybridRetriever(
        container.settings.retrieval,
        container.embedder(),
        container.vector_store(),
        container.lexical_index(),
        container,
    )
