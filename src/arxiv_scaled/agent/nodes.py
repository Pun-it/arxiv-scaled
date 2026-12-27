"""Workflow nodes. Each one uses the LLM when there is one, else a fixed rule."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Literal, TypedDict, TypeVar

from pydantic import BaseModel

from arxiv_scaled.agent.generate import abstain
from arxiv_scaled.agent.prompts import render
from arxiv_scaled.agent.safety import escape, history_block, passages
from arxiv_scaled.agent.text import terms
from arxiv_scaled.core.errors import LLMError
from arxiv_scaled.core.models import (
    ARXIV_ID_PATTERN,
    AgentEvent,
    Answer,
    AnswerStatus,
    AskRequest,
    LLMTask,
    RetrievalRequest,
    SearchFilter,
    SearchHit,
    Turn,
)
from arxiv_scaled.core.ports import AnswerGenerator, LLMClient, Retriever
from arxiv_scaled.core.settings import Settings

T = TypeVar("T")

_ID_IN_TEXT = re.compile(rf"(?<![\w.\-])({ARXIV_ID_PATTERN[1:-1]})(?:v\d+)?(?![\d/])")
_GREETING = re.compile(r"^\W*(hi|hello|hey|thanks|thank you|bye|good (morning|evening))\b", re.I)
_REFERS_BACK = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|former|latter|same)\b", re.I
)


class Cancelled(Exception):
    pass


@dataclass
class Run:
    emit: Callable[[AgentEvent], None] = lambda event: None
    cancel: Event = field(default_factory=Event)
    steps: list[str] = field(default_factory=list)

    def check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled

    def step(self, text: str) -> None:
        self.check()
        self.steps.append(text)
        self.emit(AgentEvent(kind="step", text=text))


@dataclass(frozen=True)
class Deps:
    settings: Settings
    retriever: Retriever
    generator: AnswerGenerator
    fallback: AnswerGenerator
    llm: LLMClient | None = None


class State(TypedDict, total=False):
    run: Run
    request: AskRequest
    history: list[Turn]
    question: str
    filter: SearchFilter
    queries: list[str]
    hits: list[SearchHit]
    relevant: list[SearchHit]
    attempt: int
    answer: Answer


class Route(BaseModel):
    route: Literal["research", "chat"]


class Query(BaseModel):
    query: str


class Queries(BaseModel):
    queries: list[str]


class Grades(BaseModel):
    relevant: list[int]


# A failed helper call costs quality, not the answer. The step list records it.
def _ask_llm(
    deps: Deps, run: Run, label: str, call: Callable[[LLMClient], T], rule: Callable[[], T]
) -> T:
    if deps.llm is None:
        return rule()
    run.check()
    try:
        return call(deps.llm)
    except LLMError as error:
        run.step(f"{label}: the model call failed, so a fixed rule ran. {error.fault}")
        return rule()


def route(deps: Deps, state: State) -> dict[str, Any]:
    run, request = state["run"], state["request"]
    question = request.question

    def rule() -> Route:
        words = terms(question)
        chat = not words or (bool(_GREETING.match(question)) and len(words) <= 3)
        return Route(route="chat" if chat else "research")

    chosen = _ask_llm(
        deps,
        run,
        "route",
        lambda llm: llm.complete_structured(
            render("route", LLMTask.CLASSIFY, 50, question=escape(question)), Route
        ),
        rule,
    )
    run.step(f"route: {chosen.route}")
    update: dict[str, Any] = {"question": question, "filter": request.filter, "attempt": 0}
    ids = tuple(dict.fromkeys(_ID_IN_TEXT.findall(question)))
    if ids and not request.filter.arxiv_ids:
        update["filter"] = request.filter.model_copy(update={"arxiv_ids": ids})
        run.step(f"route: search only in {', '.join(ids)}")
    if chosen.route == "chat":
        update["answer"] = abstain("This is not a research question. Ask about a paper or topic.")
    return update


def _standalone(deps: Deps, run: Run, question: str, history: Sequence[Turn]) -> str:
    if not history:
        return question

    def rule() -> Query:
        previous = next((t.content for t in reversed(history) if t.role == "user"), "")
        follow_up = _REFERS_BACK.search(question) or len(terms(question)) <= 2
        return Query(query=f"{previous} {question}".strip() if follow_up else question)

    result = _ask_llm(
        deps,
        run,
        "rewrite",
        lambda llm: llm.complete_structured(
            render(
                "rewrite",
                LLMTask.REWRITE,
                200,
                history=history_block(history),
                question=escape(question),
            ),
            Query,
        ),
        rule,
    )
    return result.query.strip()[:4000] or question


def _expansions(deps: Deps, run: Run, question: str) -> list[str]:
    options = deps.settings.agent.query_expansion
    queries: list[str] = []

    def listed(name: str, rule: Callable[[], Queries]) -> list[str]:
        request = render(name, LLMTask.REWRITE, 300, question=escape(question))
        return _ask_llm(
            deps, run, name, lambda llm: llm.complete_structured(request, Queries), rule
        ).queries[:3]

    def keywords() -> Queries:
        return Queries(queries=[" ".join(terms(question))])

    def split() -> Queries:
        parts = [p for p in re.split(r"\?\s+|;|\band\b", question) if len(terms(p)) >= 2]
        return Queries(queries=parts if len(parts) > 1 else [])

    if "multi_query" in options:
        queries += listed("multi_query", keywords)
    if "sub_questions" in options:
        queries += listed("sub_questions", split)
    if "hyde" in options:
        # Without a model there is no hypothetical passage, and the question stands alone.
        request = render("hyde", LLMTask.REWRITE, 300, question=escape(question))
        queries.append(
            _ask_llm(deps, run, "hyde", lambda llm: llm.complete(request).text, lambda: "")
        )
    return queries


def rewrite(deps: Deps, state: State) -> dict[str, Any]:
    run = state["run"]
    question = _standalone(deps, run, state["question"], state["history"])
    if question != state["question"]:
        run.step(f"rewrite: {question}")
    queries = [question, *_expansions(deps, run, question)]
    queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    return {"question": question, "queries": queries}


def _fuse(rankings: Sequence[list[SearchHit]], k: int, top_k: int) -> list[SearchHit]:
    if len(rankings) == 1:
        return rankings[0][:top_k]
    scores: dict[str, float] = {}
    hits: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = hit.chunk.chunk_id
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
            hits.setdefault(key, hit)
    best = sorted(scores, key=lambda key: -scores[key])[:top_k]
    return [hits[key].model_copy(update={"score": scores[key]}) for key in best]


def retrieve(deps: Deps, state: State) -> dict[str, Any]:
    run, request = state["run"], state["request"]
    top_k = request.top_k or deps.settings.retrieval.top_k
    rankings = []
    for query in state["queries"]:
        run.check()
        rankings.append(
            deps.retriever.retrieve(
                RetrievalRequest(
                    query=query, top_k=top_k, filter=state["filter"], options=request.options
                )
            )
        )
    hits = _fuse(rankings, deps.settings.retrieval.rrf_k, top_k)
    run.step(f"retrieve: {len(hits)} passages for {len(rankings)} queries")
    return {"hits": hits}


def grade(deps: Deps, state: State) -> dict[str, Any]:
    run, hits, question = state["run"], state["hits"], state["question"]
    minimum = deps.settings.agent.min_evidence_score
    dense = [h.scores.dense for h in hits if h.scores.dense is not None]
    if dense and max(dense) < minimum:
        run.step("grade: the best passage is below the minimum evidence score")
        return {"relevant": []}

    def rule() -> Grades:
        wanted = set(terms(question))
        return Grades(
            relevant=[
                number
                for number, hit in enumerate(hits, start=1)
                if (
                    hit.scores.dense >= minimum
                    if hit.scores.dense is not None
                    else wanted & set(terms(f"{hit.chunk.metadata.title} {hit.chunk.text}"))
                )
            ]
        )

    grades = (
        _ask_llm(
            deps,
            run,
            "grade",
            lambda llm: llm.complete_structured(
                render(
                    "grade",
                    LLMTask.GRADE,
                    200,
                    question=escape(question),
                    passages=passages(hits),
                ),
                Grades,
            ),
            rule,
        )
        if hits
        else Grades(relevant=[])
    )
    relevant = [hit for number, hit in enumerate(hits, start=1) if number in grades.relevant]
    run.step(f"grade: {len(relevant)} of {len(hits)} passages are relevant")
    return {"relevant": relevant}


def after_grade(deps: Deps, state: State) -> str:
    if state["relevant"]:
        return "generate"
    return "refine" if state["attempt"] < deps.settings.agent.max_rewrites else "give_up"


def refine(deps: Deps, state: State) -> dict[str, Any]:
    run, question = state["run"], state["question"]
    result = _ask_llm(
        deps,
        run,
        "refine",
        lambda llm: llm.complete_structured(
            render("refine", LLMTask.REWRITE, 200, question=escape(question)), Query
        ),
        lambda: Query(query=" ".join(terms(question))),
    )
    query = result.query.strip() or question
    run.step(f"refine: search again for '{query}'")
    return {"queries": [query], "attempt": state["attempt"] + 1}


def give_up(deps: Deps, state: State) -> dict[str, Any]:
    return {"answer": abstain("No relevant passage is in the index.", state["hits"])}


def _draft(generator: AnswerGenerator, state: State) -> Answer:
    run = state["run"]
    for event in generator.stream(state["question"], state["relevant"], state["history"]):
        run.check()
        if event.kind == "answer" and event.answer is not None:
            return event.answer
        run.emit(event)
    raise LLMError("The answer generator returned no answer.", "Ask the question again.")


def generate(deps: Deps, state: State) -> dict[str, Any]:
    run = state["run"]
    run.step("generate: write the answer")
    try:
        return {"answer": _draft(deps.generator, state)}
    except LLMError as error:
        run.step(f"generate: the model failed, so the answer quotes the sources. {error.fault}")
        return {"answer": _draft(deps.fallback, state)}


# Generators can come from plugins, so the citations are checked against the retrieval again.
def verify(deps: Deps, state: State) -> dict[str, Any]:
    run, answer = state["run"], state["answer"]
    if answer.status is AnswerStatus.ABSTAINED:
        return {}
    known = {hit.chunk.chunk_id for hit in state["relevant"]}
    markers = {c.marker for c in answer.citations}
    cited = {int(m) for m in re.findall(r"\[(\d+)\]", answer.text)}
    if cited <= markers and all(c.chunk_id in known for c in answer.citations):
        run.step(f"verify: {len(answer.citations)} citations point to retrieved passages")
        return {}
    run.step("verify: a citation points to no retrieved passage")
    return {"answer": abstain("The answer cited a source that was not retrieved.", state["hits"])}
