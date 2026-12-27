import logging
import re
from collections.abc import Sequence
from itertools import combinations

from pydantic import BaseModel

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError, LLMError
from arxiv_scaled.core.models import (
    Citation,
    ClaimConflict,
    LLMTask,
    ReportSection,
    ResearchReport,
    RetrievalRequest,
    SearchFilter,
    SearchHit,
)
from arxiv_scaled.strategies.prompting import as_query, block, clean
from arxiv_scaled.strategies.prompting import request as llm_request
from arxiv_scaled.strategies.text import sentence_spans, terms

logger = logging.getLogger(__name__)

_HITS = 5
_PAPERS = 3
_SHARED_TERMS = 3
_ASPECTS = (
    ("Overview", ""),
    ("Methods", "method approach"),
    ("Results", "results evaluation accuracy"),
    ("Limits", "limitations failure cases"),
)
_NEGATION = re.compile(r"\b(?:not|no|never|cannot|fails?|without|neither|nor)\b|n't\b", re.I)
_OPPOSITES = tuple(
    (re.compile(rf"\b(?:{up})\w*", re.I), re.compile(rf"\b(?:{down})\w*", re.I))
    for up, down in (
        ("increas", "decreas|reduc"),
        ("improv", "degrad|hurt|harm|worsen"),
        ("outperform", "underperform"),
        ("higher|better", "lower|worse"),
    )
)
_MARKER = re.compile(r"\[(\d+)\]")


class Outline(BaseModel):
    questions: list[str]


def disagrees(first: str, second: str) -> bool:
    if len(set(terms(first)) & set(terms(second))) < _SHARED_TERMS:
        return False
    if bool(_NEGATION.search(first)) != bool(_NEGATION.search(second)):
        return True
    return any(
        (up.search(first) and down.search(second) and not up.search(second))
        or (down.search(first) and up.search(second) and not down.search(second))
        for up, down in _OPPOSITES
    )


def best_sentence(question: str, text: str) -> str:
    wanted = set(terms(question))
    spans = sentence_spans(text)
    if not spans:
        return text.strip()
    start, end = max(spans, key=lambda s: len(wanted & set(terms(text[s[0] : s[1]]))))
    return text[start:end]


class Researcher:
    """Outline, evidence for each sub-question, disagreements, and a cited report."""

    def __init__(self, container: Container) -> None:
        self._container = container

    def outline(self, question: str) -> list[tuple[str, str]]:
        limit = self._container.settings.strategies.research_questions
        llm = self._container.llm()
        if llm is not None:
            instruction = f"Split the research question in at most {limit} short sub-questions."
            try:
                outline = llm.complete_structured(
                    llm_request(instruction, block("question", question), LLMTask.REWRITE),
                    Outline,
                )
                found = [q for q in (as_query(q) for q in outline.questions) if q]
                if found:
                    return [(q, q) for q in found[:limit]]
            except LLMError as error:
                logger.warning("Outline by model failed, using fixed aspects: %s", error)
        return [(name, f"{question} {extra}".strip()) for name, extra in _ASPECTS[:limit]]

    def _write(self, question: str, evidence: Sequence[tuple[int, str]]) -> str | None:
        llm = self._container.llm()
        if llm is None:
            return None
        passages = "\n".join(block(f"passage-{marker}", text) for marker, text in evidence)
        instruction = (
            "Answer the question from the passages only. Write at most four sentences. "
            "End each sentence with the number of its passage, such as [2]."
        )
        try:
            reply = llm.complete(
                llm_request(instruction, f"{block('question', question)}\n{passages}")
            )
        except LLMError as error:
            logger.warning("Section by model failed, using quotes: %s", error)
            return None
        known = {marker for marker, _ in evidence}
        # A sentence without a known marker has no source, so it is removed.
        kept = []
        # Move a marker that follows the period into its sentence.
        text = re.sub(r"([.!?])\s*((?:\[\d+\])+)", r" \2\1", clean(reply.text))
        for start, end in sentence_spans(text):
            sentence = text[start:end]
            markers = {int(m) for m in _MARKER.findall(sentence)}
            if markers and markers <= known:
                kept.append(sentence)
        return " ".join(kept) or None

    def research(self, question: str, filter: SearchFilter = SearchFilter()) -> ResearchReport:
        if not question.strip():
            raise ConfigError("The research question is empty.", "Write a question.")
        parse = self._container.registry.create("query_parser", "default", self._container)
        question, filter = parse(question, filter)
        if not question:
            raise ConfigError("The research question has filters only.", "Write a question.")
        retriever = self._container.retriever()
        citations: dict[str, Citation] = {}
        sections: list[ReportSection] = []
        claims: dict[str, tuple[str, int]] = {}
        by_model = False
        for heading, query in self.outline(question):
            hits: list[SearchHit] = retriever.retrieve(
                RetrievalRequest(query=query[:4000], top_k=_HITS, filter=filter)
            )
            evidence: list[tuple[int, str]] = []
            quotes: list[str] = []
            papers: set[str] = set()
            for hit in hits:
                chunk = hit.chunk
                if chunk.arxiv_id in papers or len(papers) >= _PAPERS:
                    continue
                papers.add(chunk.arxiv_id)
                quote = best_sentence(query, chunk.text)
                citation = citations.setdefault(
                    chunk.chunk_id,
                    Citation(
                        marker=len(citations) + 1,
                        arxiv_id=chunk.arxiv_id,
                        version=chunk.version,
                        chunk_id=chunk.chunk_id,
                        title=chunk.metadata.title,
                        url=chunk.metadata.url,
                        quote=quote,
                        impact=hit.impact,
                    ),
                )
                evidence.append((citation.marker, chunk.text))
                quotes.append(f'"{quote}" [{citation.marker}]')
                claims.setdefault(quote, (chunk.arxiv_id, citation.marker))
            written = self._write(query, evidence) if evidence else None
            by_model = by_model or written is not None
            text = written or "\n".join(quotes) or "The indexed papers hold no evidence for this."
            markers = tuple(dict.fromkeys(int(m) for m in _MARKER.findall(text)))
            sections.append(
                ReportSection(heading=heading, question=query, text=text, markers=markers)
            )
        conflicts = tuple(
            ClaimConflict(first=a, first_marker=m, second=b, second_marker=n)
            for (a, (paper, m)), (b, (other, n)) in combinations(claims.items(), 2)
            if paper != other and disagrees(a, b)
        )
        return ResearchReport(
            question=question,
            sections=tuple(sections),
            citations=tuple(citations.values()),
            conflicts=conflicts,
            written_by_model=by_model,
        )


def build(container: Container) -> Researcher:
    return Researcher(container)
