import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse  # type: ignore[import-untyped]

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import Chunk, RetrievalRequest, SearchHit
from arxiv_scaled.core.ports import Vectors
from arxiv_scaled.strategies.base import Corpus, PaperCache, merge, pool_size
from arxiv_scaled.strategies.text import key_terms, sentence_spans

_SYNONYMS_PER_TERM = 5
_BLOCK = 256


# adjacency[i, j] is the weight of the edge from j to i. A walk that cannot move restarts.
def personalized_pagerank(
    adjacency: sparse.csr_matrix,
    seeds: NDArray[np.float64],
    damping: float = 0.5,
    iterations: int = 100,
    tolerance: float = 1e-10,
) -> NDArray[np.float64]:
    total = seeds.sum()
    if total <= 0:
        return np.zeros(len(seeds))
    start = seeds / total
    out = np.asarray(adjacency.sum(axis=0), dtype=np.float64).ravel()
    inverse = np.divide(1.0, out, out=np.zeros_like(out), where=out > 0)
    walk = adjacency @ sparse.diags(inverse)
    rank = start.copy()
    for _ in range(iterations):
        dangling = rank[out == 0].sum()
        following = (1 - damping) * start + damping * (walk @ rank + dangling * start)
        done = np.abs(following - rank).sum() < tolerance
        rank = following
        if done:
            break
    return np.asarray(rank, dtype=np.float64)


@dataclass
class TermGraph:
    terms: dict[str, int]
    idf: NDArray[np.float64]
    vectors: Vectors
    # (arXiv ID, chunk ID), in node order after the terms and the sentences.
    chunks: list[tuple[str, str]]
    first_chunk: int
    adjacency: sparse.csr_matrix


def extract(chunks: Sequence[Chunk]) -> list[list[object]]:
    return [
        [c.chunk_id, [key_terms(c.text[start:end]) for start, end in sentence_spans(c.text)]]
        for c in chunks
    ]


class GraphStrategy:
    """Personalized PageRank over terms, sentences, and chunks. No LLM at index time."""

    def __init__(self, container: Container) -> None:
        self._container = container
        self._corpus = Corpus(container)
        self._cache = PaperCache(container, "graph", extract)
        self._built: tuple[int, TermGraph] | None = None

    def graph(self) -> TermGraph:
        entries, version = self._cache.refresh()
        if self._built is None or self._built[0] != version:
            self._built = (version, self._link(entries))
        return self._built[1]

    def _link(self, entries: dict[str, list[list[object]]]) -> TermGraph:
        settings = self._container.settings.strategies
        sentences: list[tuple[int, set[str]]] = []
        chunks: list[tuple[str, str]] = []
        for arxiv_id, payload in entries.items():
            for chunk_id, found in payload:
                for words in found:  # type: ignore[attr-defined]
                    sentences.append((len(chunks), set(words)))
                chunks.append((arxiv_id, str(chunk_id)))
        frequency = Counter(term for _, words in sentences for term in words)
        # A pair that occurs once is noise, and a term in most sentences links everything.
        limit = len(sentences) / 2 if len(sentences) > 20 else len(sentences)
        kept = [t for t, n in frequency.most_common() if n <= limit and (" " not in t or n > 1)][
            : settings.graph_max_terms
        ]
        terms = {term: index for index, term in enumerate(kept)}
        idf = np.array([math.log(1 + len(sentences) / frequency[t]) for t in kept])
        embedder = self._container.embedder()
        vectors = (
            embedder.embed_documents(kept)
            if kept
            else np.zeros((0, embedder.dimension), dtype=np.float32)
        )
        first_chunk = len(kept) + len(sentences)
        rows: list[int] = []
        columns: list[int] = []
        weights: list[float] = []

        def link(a: int, b: int, weight: float) -> None:
            rows.extend((a, b))
            columns.extend((b, a))
            weights.extend((weight, weight))

        for number, (chunk, words) in enumerate(sentences):
            node = len(kept) + number
            link(node, first_chunk + chunk, 1.0)
            for term in words:
                if term in terms:
                    link(terms[term], node, float(idf[terms[term]]))
        for a, b, similarity in synonyms(vectors, settings.graph_synonym_threshold):
            link(a, b, similarity)
        size = first_chunk + len(chunks)
        adjacency = sparse.csr_matrix((weights, (rows, columns)), shape=(size, size))
        return TermGraph(terms, idf, vectors, chunks, first_chunk, adjacency)

    def _seeds(self, request: RetrievalRequest, graph: TermGraph) -> NDArray[np.float64]:
        settings = self._container.settings.strategies
        embedder = self._container.embedder()
        entity = np.zeros(graph.adjacency.shape[0])
        for term in set(key_terms(request.query)):
            node = graph.terms.get(term)
            if node is None and len(graph.terms):
                similarity = graph.vectors @ embedder.embed_documents([term])[0]
                best = int(np.argmax(similarity))
                node = best if similarity[best] >= settings.graph_synonym_threshold else None
            if node is not None:
                entity[node] = graph.idf[node]
        passage = np.zeros_like(entity)
        position = {chunk_id: n for n, (_, chunk_id) in enumerate(graph.chunks)}
        dense = self._container.vector_store().search(
            embedder.embed_query(request.query), pool_size(self._container, request), request.filter
        )
        for hit in dense:
            if hit.chunk.chunk_id in position:
                passage[graph.first_chunk + position[hit.chunk.chunk_id]] = max(hit.score, 0)
        share = settings.graph_passage_weight if entity.any() else 1.0
        return np.asarray(
            (1 - share) * entity / (entity.sum() or 1) + share * passage / (passage.sum() or 1),
            dtype=np.float64,
        )

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        graph = self.graph()
        if not graph.chunks:
            return list(hits)
        rank = personalized_pagerank(
            graph.adjacency,
            self._seeds(request, graph),
            self._container.settings.strategies.graph_damping,
        )[graph.first_chunk :]
        ranked = []
        for n in np.argsort(-rank, kind="stable"):
            if rank[n]:
                ranked.append((graph.chunks[n][0], graph.chunks[n][1], float(rank[n])))
        found = self._corpus.hits(ranked, request.filter, pool_size(self._container, request))
        return merge(hits, found, "graph")


# Pairs of terms whose vectors are near. Compares one block of rows at a time to save memory.
def synonyms(vectors: Vectors, threshold: float) -> list[tuple[int, int, float]]:
    pairs: dict[tuple[int, int], float] = {}
    for start in range(0, len(vectors), _BLOCK):
        similarity = vectors[start : start + _BLOCK] @ vectors.T
        for offset, row in enumerate(similarity):
            term = start + offset
            near = np.flatnonzero(row >= threshold)
            near = near[near != term]
            for other in near[np.argsort(-row[near], kind="stable")][:_SYNONYMS_PER_TERM]:
                pairs[(min(term, int(other)), max(term, int(other)))] = min(float(row[other]), 1.0)
    return [(a, b, weight) for (a, b), weight in pairs.items()]


def build(container: Container) -> GraphStrategy:
    return GraphStrategy(container)
