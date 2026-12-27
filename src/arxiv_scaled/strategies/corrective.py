import logging
from collections import Counter
from collections.abc import Sequence

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import LLMError
from arxiv_scaled.core.models import LLMTask, RetrievalRequest, SearchHit
from arxiv_scaled.core.ports import RetrievalStrategy
from arxiv_scaled.strategies.base import merge, traced
from arxiv_scaled.strategies.prompting import as_query, block
from arxiv_scaled.strategies.prompting import request as llm_request
from arxiv_scaled.strategies.text import terms

logger = logging.getLogger(__name__)

_FEEDBACK_HITS = 3
_FEEDBACK_TERMS = 5


# The share of the question terms that the passages hold.
def coverage(question: str, hits: Sequence[SearchHit]) -> float:
    wanted = set(terms(question))
    found = {t for h in hits for t in terms(f"{h.chunk.metadata.title} {h.chunk.text}")}
    return len(wanted & found) / len(wanted) if wanted else 1.0


# Adds the frequent words of the best passages to the question.
def expand(question: str, hits: Sequence[SearchHit]) -> str:
    known = set(terms(question))
    counts = Counter(
        t for h in hits[:_FEEDBACK_HITS] for t in terms(h.chunk.text) if t not in known
    )
    return " ".join([question, *(t for t, _ in counts.most_common(_FEEDBACK_TERMS))])


class CorrectiveStrategy:
    """A scorer outside the model grades the evidence. Weak evidence starts a new search."""

    def __init__(self, container: Container, search: RetrievalStrategy) -> None:
        self._container = container
        self._search = search

    def grade(self, question: str, hits: Sequence[SearchHit]) -> float:
        if not hits:
            return 0.0
        if self._container.settings.strategies.grader == "coverage":
            return coverage(question, hits)
        return self._container.reranker().rerank(question, hits, 1)[0].score

    def _refine(self, question: str, hits: Sequence[SearchHit]) -> str:
        llm = self._container.llm()
        if llm is not None:
            instruction = (
                "Rewrite the question as a better search query. Reply with the query only."
            )
            try:
                reply = llm.complete(
                    llm_request(instruction, block("question", question), LLMTask.REWRITE, 64)
                )
                if query := as_query(reply.text):
                    return query
            except LLMError as error:
                logger.warning("Query rewrite failed, using words from the passages: %s", error)
        return expand(question, hits)

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        settings = self._container.settings.strategies
        best = list(hits)
        score = self.grade(request.query, best[: request.top_k])
        query = request.query
        for _ in range(settings.corrective_rounds):
            if score >= settings.corrective_threshold:
                break
            query = self._refine(query, best)
            again = self._search.retrieve(request.model_copy(update={"query": query}))
            candidate = merge(best, again, "corrective") if best else again
            graded = self.grade(request.query, candidate[: request.top_k])
            # A round that does not raise the grade is dropped.
            if graded <= score:
                break
            best, score = candidate, graded
        return [
            traced(hit, "corrective:grade", score).model_copy(update={"score": hit.score})
            for hit in best
        ]


def build(container: Container) -> CorrectiveStrategy:
    return CorrectiveStrategy(container, container.registry.create("strategy", "hybrid", container))
