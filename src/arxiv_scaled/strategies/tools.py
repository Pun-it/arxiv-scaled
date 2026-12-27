import logging
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError, LLMOutputError
from arxiv_scaled.core.models import Chunk, LLMTask, RetrievalRequest, SearchFilter, SearchHit
from arxiv_scaled.strategies.base import Corpus, merge, pool_size
from arxiv_scaled.strategies.prompting import as_query, block
from arxiv_scaled.strategies.prompting import request as llm_request

logger = logging.getLogger(__name__)

_SHOWN = 5
_PREVIEW = 400


class ToolCall(BaseModel):
    tool: Literal["search", "open", "find", "done"]
    query: str = ""
    arxiv_id: str = ""
    section: str = ""


class SearchTools:
    """search, open, and find-in-paper. Each one stays inside the filter of the request."""

    def __init__(self, container: Container, filter: SearchFilter) -> None:
        self._container = container
        self._corpus = Corpus(container)
        self._filter = filter

    def search(self, query: str) -> list[Chunk]:
        hybrid = self._container.registry.create("retriever", "hybrid", self._container)
        request = RetrievalRequest(query=query, top_k=_SHOWN, filter=self._filter)
        return [hit.chunk for hit in hybrid.retrieve(request)]

    def open(self, arxiv_id: str, section: str = "") -> list[Chunk]:
        return [
            c
            for c in self._corpus.chunks(arxiv_id)
            if self._filter.matches_chunk(c) and section.casefold() in c.section.casefold()
        ][:_SHOWN]

    # Plain text match. A model must not send a regular expression.
    def find(self, arxiv_id: str, text: str) -> list[Chunk]:
        needle = text.casefold()
        return [
            c
            for c in self._corpus.chunks(arxiv_id)
            if needle and needle in c.text.casefold() and self._filter.matches_chunk(c)
        ][:_SHOWN]


class ToolStrategy:
    """A strong model calls the search tools for a limited number of steps."""

    def __init__(self, container: Container) -> None:
        self._container = container

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        llm = self._container.llm()
        if llm is None:
            raise ConfigError(
                "The pipeline stage 'tools' needs a language model and none is set.",
                "Set ARXIV_SCALED_LLM__PROVIDER, or remove 'tools' from the pipeline.",
            )
        tools = SearchTools(self._container, request.filter)
        found: dict[str, Chunk] = {}
        notes: list[str] = []
        instruction = (
            "You collect evidence for the question. Each reply calls one tool: "
            "search(query), open(arxiv_id, section), find(arxiv_id, query), or done."
        )
        for _ in range(self._container.settings.strategies.tool_steps):
            data = "\n".join([block("question", request.query), *notes])
            try:
                call = llm.complete_structured(
                    llm_request(instruction, data, LLMTask.REWRITE, 128), ToolCall
                )
            except LLMOutputError as error:
                if not found:
                    raise
                logger.warning("The model stopped following the tool format: %s", error)
                break
            if call.tool == "done":
                break
            if call.tool == "search":
                chunks = tools.search(query) if (query := as_query(call.query)) else []
            elif call.tool == "open":
                chunks = tools.open(call.arxiv_id, call.section)
            else:
                chunks = tools.find(call.arxiv_id, call.query)
            found.update((c.chunk_id, c) for c in chunks)
            listing = "\n".join(f"{c.arxiv_id} / {c.section}: {c.text[:_PREVIEW]}" for c in chunks)
            notes.append(f"{call.tool} gave:\n{block('result', listing or 'nothing')}")
        own = [SearchHit(chunk=c, score=1 / n) for n, c in enumerate(found.values(), start=1)]
        return merge(hits, own[: pool_size(self._container, request)], "tools")


def build(container: Container) -> ToolStrategy:
    return ToolStrategy(container)
