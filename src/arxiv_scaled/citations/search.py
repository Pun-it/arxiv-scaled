import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from arxiv_scaled.core.models import RetrievalRequest, SearchFilter, SearchHit
from arxiv_scaled.core.ports import CitationLibrary, Retriever
from arxiv_scaled.index.filters import FilterError, merge_filters, parse_query

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_SORT = re.compile(r"(?<!\S)sort:(\S+)", re.IGNORECASE)
_RRF_K = 60


def resolve_filter(library: CitationLibrary, filter: SearchFilter) -> SearchFilter | None:
    """Turns min_citations into arXiv IDs. None means that no paper can match."""
    if filter.min_citations is None:
        return filter
    ids = library.cited_at_least(filter.min_citations)
    if filter.arxiv_ids:
        ids = sorted(set(ids) & set(filter.arxiv_ids))
    if not ids:
        return None
    return filter.model_copy(update={"arxiv_ids": tuple(ids), "min_citations": None})


# Unknown counts go last. They are not zero.
def by_citations(hits: Sequence[SearchHit]) -> list[SearchHit]:
    def key(hit: SearchHit) -> tuple[bool, int]:
        count = hit.impact.citation_count if hit.impact else None
        return count is None, -(count or 0)

    return sorted(hits, key=key)


# Works on ranks, so the order of the diversity step holds when the boost is zero.
def boosted(hits: Sequence[SearchHit], boost: float) -> list[SearchHit]:
    def key(item: tuple[int, SearchHit]) -> float:
        rank, hit = item
        share = hit.impact.percentile if hit.impact else None
        return -(1 + boost * (share or 0.0)) / (_RRF_K + rank)

    return [hit for _, hit in sorted(enumerate(hits), key=key)]


class CitedRetriever:
    def __init__(self, container: "Container", inner: Retriever) -> None:
        self._container = container
        self.inner = inner

    def _annotate(self, hits: Sequence[SearchHit]) -> list[SearchHit]:
        impacts = self._container.citations().impacts([h.chunk.arxiv_id for h in hits])
        return [h.model_copy(update={"impact": impacts.get(h.chunk.arxiv_id)}) for h in hits]

    def retrieve(self, request: RetrievalRequest) -> list[SearchHit]:
        telemetry = self._container.telemetry()
        with telemetry.span("retrieval"):
            hits = self._retrieve(request)
        telemetry.count("retrieval_hits_total", len(hits))
        return hits

    def _retrieve(self, request: RetrievalRequest) -> list[SearchHit]:
        sort = request.options.sort
        for value in _SORT.findall(request.query):
            if value.lower() not in ("citations", "relevance"):
                raise FilterError(
                    f"'{value}' is not a sort order.", "Use sort:citations or sort:relevance."
                )
            sort = "citations" if value.lower() == "citations" else "relevance"
        words, parsed = parse_query(_SORT.sub(" ", request.query))
        if not words:
            raise FilterError("The query has filters only.", "Add one or more search words.")
        filter = merge_filters(request.filter, parsed)
        if filter.min_citations is not None:
            resolved = resolve_filter(self._container.citations(), filter)
            if resolved is None:
                return []
            filter = resolved
        boost = self._container.settings.retrieval.citation_boost
        top_k = request.top_k
        # A new order needs more candidates than the caller gets.
        wider = min(100, top_k * 4) if sort == "citations" or boost else top_k
        hits = self._annotate(
            self.inner.retrieve(
                request.model_copy(update={"query": words, "filter": filter, "top_k": wider})
            )
        )
        if sort == "citations":
            hits = by_citations(hits)
        elif boost:
            hits = boosted(hits, boost)
        return hits[:top_k]

    def similar(
        self, arxiv_id: str, top_k: int = 8, filter: SearchFilter = SearchFilter()
    ) -> list[SearchHit]:
        if filter.min_citations is not None:
            resolved = resolve_filter(self._container.citations(), filter)
            if resolved is None:
                return []
            filter = resolved
        return self._annotate(self.inner.similar(arxiv_id, top_k, filter))


def build(container: "Container") -> CitedRetriever:
    name = container.settings.retrieval.retriever
    return CitedRetriever(container, container.registry.create("retriever", name, container))
