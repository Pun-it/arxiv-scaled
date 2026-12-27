from collections.abc import Sequence

import numpy as np
from scipy import sparse  # type: ignore[import-untyped]

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import RetrievalRequest, SearchHit
from arxiv_scaled.strategies.base import Corpus, merge, pool_size
from arxiv_scaled.strategies.graph import personalized_pagerank


# adjacency[target, source] is the weight of one step from source to target.
def link_matrix(
    links: Sequence[tuple[str, str, float]],
) -> tuple[list[str], sparse.csr_matrix]:
    papers = sorted({key for source, target, _ in links for key in (source, target)})
    position = {paper: n for n, paper in enumerate(papers)}
    rows = [position[target] for _, target, _ in links]
    columns = [position[source] for source, _, _ in links]
    weights = [weight for _, _, weight in links]
    size = len(papers)
    return papers, sparse.csr_matrix((weights, (rows, columns)), shape=(size, size))


class CitationStrategy:
    """PageRank over citations and coupling. It needs citation data and else changes nothing."""

    def __init__(self, container: Container) -> None:
        self._container = container
        self._corpus = Corpus(container)

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        papers, adjacency = link_matrix(self._container.citations().links())
        if not papers:
            return list(hits)
        vector = self._container.embedder().embed_query(request.query)
        store = self._container.vector_store()
        size = pool_size(self._container, request)
        start = hits or store.search(vector, size, request.filter)
        position = {paper: n for n, paper in enumerate(papers)}
        seeds = np.zeros(adjacency.shape[0])
        for rank, arxiv_id in enumerate(dict.fromkeys(h.chunk.arxiv_id for h in start), start=1):
            if arxiv_id in position:
                seeds[position[arxiv_id]] = 1 / rank
        ranks = personalized_pagerank(
            adjacency, seeds, self._container.settings.strategies.graph_damping
        )
        found: list[SearchHit] = []
        for number in np.argsort(-ranks, kind="stable"):
            if not ranks[number] or len(found) >= size:
                break
            chunks = [
                c for c in self._corpus.chunks(papers[number]) if request.filter.matches_chunk(c)
            ]
            if not chunks:
                continue
            vectors = store.get_vectors([c.chunk_id for c in chunks])
            best = max(chunks, key=lambda c: float(vectors[c.chunk_id] @ vector))
            found.append(SearchHit(chunk=best, score=float(ranks[number])))
        return merge(hits, found, "citation")


def build(container: Container) -> CitationStrategy:
    return CitationStrategy(container)
