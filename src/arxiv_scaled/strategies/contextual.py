import logging
from collections.abc import Sequence

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import LLMError
from arxiv_scaled.core.models import Chunk, LLMTask, RetrievalRequest, SearchHit
from arxiv_scaled.core.ports import Vectors
from arxiv_scaled.core.taxonomy import load_taxonomy
from arxiv_scaled.strategies.base import Corpus, PaperCache, merge, pool_size
from arxiv_scaled.strategies.prompting import block, clean
from arxiv_scaled.strategies.prompting import request as llm_request
from arxiv_scaled.strategies.text import BM25, terms

logger = logging.getLogger(__name__)


def context_line(chunk: Chunk) -> str:
    meta = chunk.metadata
    code = next(iter(meta.labels), meta.primary_category)
    category = load_taxonomy().get(code)
    topic = category.name if category else code
    section = f" Section: {chunk.section}." if chunk.section else ""
    return f"Paper: {meta.title}.{section} Topic: {topic}."


class ContextualStrategy:
    """Searches chunks with a context line in front. The hits keep the original text."""

    def __init__(self, container: Container) -> None:
        self._container = container
        self._corpus = Corpus(container)
        self._by_model = container.settings.strategies.contextual_llm
        kind = "context:model" if self._by_model else "context"
        self._cache = PaperCache(container, kind, self._describe)
        self._built: tuple[int, list[tuple[str, str]], Vectors, BM25] | None = None

    def _describe(self, chunks: list[Chunk]) -> list[list[str]]:
        llm = self._container.llm() if self._by_model else None
        rows = []
        for chunk in chunks:
            line = context_line(chunk)
            if llm is not None:
                data = f"{block('paper', chunk.metadata.title)}\n{block('passage', chunk.text)}"
                instruction = "Say in one sentence what the passage is about in this paper."
                try:
                    reply = llm.complete(llm_request(instruction, data, LLMTask.SUMMARIZE, 96))
                    line = f"{line} {clean(reply.text)}"
                except LLMError as error:
                    logger.warning("Context by model failed for %s: %s", chunk.chunk_id, error)
            rows.append([chunk.chunk_id, f"{line}\n{chunk.text}"])
        return rows

    def _index(self) -> tuple[int, list[tuple[str, str]], Vectors, BM25]:
        entries, version = self._cache.refresh()
        if self._built is None or self._built[0] != version:
            keys = [(paper, chunk_id) for paper, rows in entries.items() for chunk_id, _ in rows]
            texts = [text for rows in entries.values() for _, text in rows]
            vectors = self._container.embedder().embed_documents(texts)
            self._built = (version, keys, vectors, BM25([terms(t) for t in texts]))
        return self._built

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        _, keys, vectors, lexical = self._index()
        if not keys:
            return list(hits)
        dense = vectors @ self._container.embedder().embed_query(request.query)
        words = lexical.scores(terms(request.query))
        fused = np.zeros(len(keys))
        for scores, order in (
            (dense, np.argsort(-dense, kind="stable")),
            (words, np.argsort(-words, kind="stable")),
        ):
            for rank, number in enumerate(order, start=1):
                if scores[number] > 0:
                    fused[number] += 1 / (60 + rank)
        ranked = []
        for n in np.argsort(-fused, kind="stable"):
            if fused[n]:
                ranked.append((keys[n][0], keys[n][1], float(fused[n])))
        found = self._corpus.hits(ranked, request.filter, pool_size(self._container, request))
        return merge(hits, found, "contextual")


def build(container: Container) -> ContextualStrategy:
    return ContextualStrategy(container)
