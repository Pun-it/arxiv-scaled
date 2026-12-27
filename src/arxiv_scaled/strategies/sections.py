import logging
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import LLMError
from arxiv_scaled.core.models import Chunk, LLMTask, RetrievalRequest, SearchHit
from arxiv_scaled.strategies.base import Corpus, merge, pool_size
from arxiv_scaled.strategies.prompting import block
from arxiv_scaled.strategies.prompting import request as llm_request
from arxiv_scaled.strategies.text import BM25, terms

logger = logging.getLogger(__name__)

_PAPERS = 8
_LISTED = 30
_CHOSEN = 6


class Choice(BaseModel):
    sections: list[int]


class SectionStrategy:
    """Walks the table of contents of each paper. It uses no vectors."""

    def __init__(self, container: Container) -> None:
        self._container = container
        self._corpus = Corpus(container)

    # None means that no model made a usable choice.
    def _ask(self, question: str, titles: Sequence[str]) -> list[int] | None:
        llm = self._container.llm()
        if llm is None:
            return None
        listing = "\n".join(f"{n}: {title}" for n, title in enumerate(titles))
        data = f"{block('question', question)}\n{block('contents', listing)}"
        instruction = f"Choose at most {_CHOSEN} section numbers that can answer the question."
        try:
            choice = llm.complete_structured(
                llm_request(instruction, data, LLMTask.GRADE, 128), Choice
            )
        except LLMError as error:
            logger.warning("Section choice by model failed, using word scores: %s", error)
            return None
        chosen = [n for n in dict.fromkeys(choice.sections) if 0 <= n < len(titles)]
        return chosen[:_CHOSEN] or None

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        query = terms(request.query)
        records = self._corpus.records(request.filter)
        if not records:
            return list(hits)
        papers = BM25([terms(f"{r.paper.title} {r.paper.abstract}") for r in records]).scores(query)
        sections: list[tuple[str, list[Chunk]]] = []
        for number in np.argsort(-papers, kind="stable")[:_PAPERS]:
            paper = records[number].paper
            contents: dict[str, list[Chunk]] = {}
            for chunk in self._corpus.chunks(paper.arxiv_id):
                if request.filter.matches_chunk(chunk):
                    contents.setdefault(chunk.section, []).append(chunk)
            sections += [(f"{paper.title} / {name}", found) for name, found in contents.items()]
        # The heading counts twice.
        scores = BM25(
            [
                terms(f"{title} {title} {' '.join(c.text for c in found)}")
                for title, found in sections
            ]
        ).scores(query)
        order = [int(n) for n in np.argsort(-scores, kind="stable")]
        listed = order[:_LISTED]
        choice = self._ask(request.query, [sections[n][0] for n in listed])
        chosen = (
            [listed[n] for n in choice] if choice else [n for n in order if scores[n]][:_CHOSEN]
        )
        chunks = [c for n in chosen for c in sections[n][1]]
        inside = BM25([terms(c.text) for c in chunks]).scores(query)
        found: list[SearchHit] = []
        for position, number in enumerate(chosen):
            start = sum(len(sections[n][1]) for n in chosen[:position])
            for offset, chunk in enumerate(sections[number][1]):
                score = float(scores[number] + inside[start + offset])
                found.append(SearchHit(chunk=chunk, score=score))
        found.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        stage = "sections:model" if choice else "sections"
        found = found[: pool_size(self._container, request)]
        return merge(hits, found, stage)


def build(container: Container) -> SectionStrategy:
    return SectionStrategy(container)
