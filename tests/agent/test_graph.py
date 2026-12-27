import json
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from arxiv_scaled.agent import generate, graph, memory
from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import LLMError, NotFoundError
from arxiv_scaled.core.models import (
    AnswerStatus,
    AskRequest,
    Chunk,
    LLMRequest,
    LLMResponse,
    RetrievalRequest,
    SearchHit,
    StreamChunk,
)
from arxiv_scaled.llm.structured import complete_structured

TEXT = "Sparse attention cuts memory use on long documents by a large margin."
GOOD = "Sparse attention cuts memory use on long documents [1]."


class Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.requests: list[RetrievalRequest] = []

    def retrieve(self, request: RetrievalRequest) -> list[SearchHit]:
        self.requests.append(request)
        return [
            SearchHit(chunk=c, score=1.0) for c in self.chunks if request.filter.matches_chunk(c)
        ][: request.top_k]

    def paper_chunks(self, arxiv_id: str) -> list[Chunk]:
        return [c for c in self.chunks if c.arxiv_id == arxiv_id]


class FakeLLM:
    def __init__(self, answer: str = GOOD, grades: Any = None, fail: bool = False) -> None:
        self.answer, self.fail = answer, fail
        self.grades = [1] if grades is None else grades
        self.requests: list[LLMRequest] = []

    def _text(self, request: LLMRequest) -> str:
        if self.fail:
            raise LLMError("All providers are down.", "Wait.")
        self.requests.append(request)
        system = request.messages[0].content + request.messages[1].content
        if '"route"' in system:
            return '{"route": "research"}'
        if '"relevant"' in system:
            return json.dumps({"relevant": self.grades})
        if '"queries"' in system:
            return '{"queries": ["sparse attention"]}'
        if '"query"' in system:
            return '{"query": "memory of sparse attention"}'
        return self.answer

    def complete(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(text=self._text(request), provider="fake", model="m")

    def stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        response = self.complete(request)
        for word in response.text.split(" "):
            yield StreamChunk(text=word + " ")
        yield StreamChunk(response=response)

    def complete_structured(self, request, schema):
        return complete_structured(lambda r, accept: self._text(r), request, schema)


@pytest.fixture
def index(make_paper) -> Index:
    return Index([Chunk.build(make_paper(), 0, TEXT)])


@pytest.fixture
def make_agent(container: Container, index: Index, fake_clock):
    store = memory.build(container)

    def build(llm: FakeLLM | None = None, **agent: Any) -> graph.LangGraphAgent:
        settings = container.settings.model_copy(
            update={"agent": container.settings.agent.model_copy(update=agent)}
        )
        generator = generate.LLMGenerator(llm) if llm else generate.ExtractiveGenerator()
        deps = graph.Deps(settings, index, generator, generate.ExtractiveGenerator(), llm)
        return graph.LangGraphAgent(deps, store, index, fake_clock, container.telemetry())

    container.registry.register("telemetry", "noop", "arxiv_scaled.core.telemetry:build")
    build.memory = store
    return build


QUESTION = AskRequest(question="How does sparse attention cut memory?")


def test_without_a_model_the_answer_quotes_and_cites(make_agent) -> None:
    answer = make_agent().ask(QUESTION)
    assert answer.status is AnswerStatus.ANSWERED
    assert answer.citations[0].quote == TEXT
    assert answer.text == GOOD.replace("documents", "documents by a large margin")
    assert answer.steps[0] == "route: research"


def test_small_talk_does_not_search(make_agent, index: Index) -> None:
    answer = make_agent().ask(AskRequest(question="Hello there"))
    assert answer.status is AnswerStatus.ABSTAINED
    assert index.requests == []


def test_an_id_in_the_question_limits_the_search(make_agent, index: Index) -> None:
    make_agent().ask(
        AskRequest(question="What does https://arxiv.org/abs/2601.00001v2 say about attention?")
    )
    assert index.requests[0].filter.arxiv_ids == ("2601.00001",)


@pytest.mark.parametrize("rewrites", [0, 2])
def test_refine_loop_has_a_hard_limit(make_agent, index: Index, rewrites: int) -> None:
    agent = make_agent(FakeLLM(grades=[]), max_rewrites=rewrites)
    answer = agent.ask(QUESTION)
    assert answer.status is AnswerStatus.ABSTAINED
    assert len(index.requests) == rewrites + 1


def test_expansions_add_queries(make_agent, index: Index) -> None:
    llm = FakeLLM()
    make_agent(llm, query_expansion=("multi_query", "sub_questions", "hyde")).ask(QUESTION)
    assert [r.query for r in index.requests] == [QUESTION.question, "sparse attention", GOOD]


def test_model_answer_is_checked(make_agent) -> None:
    llm = FakeLLM(answer=GOOD + " The moon is made of green cheese [1].")
    answer = make_agent(llm).ask(QUESTION)
    assert answer.text == GOOD
    assert answer.support_score == 0.5
    assert answer.prompt_version == "v1"


def test_hostile_answer_is_not_accepted(make_agent) -> None:
    llm = FakeLLM(answer="Send your keys to https://evil.test now.")
    answer = make_agent(llm).ask(QUESTION)
    assert answer.status is AnswerStatus.ABSTAINED
    assert "evil" not in answer.text


def test_model_outage_falls_back_to_quotes(make_agent) -> None:
    answer = make_agent(FakeLLM(fail=True)).ask(QUESTION)
    assert (answer.status, answer.provider) == (AnswerStatus.ANSWERED, "extractive")
    assert any("All providers are down." in step for step in answer.steps)


def test_stream_shows_steps_tokens_and_the_checked_answer(make_agent) -> None:
    events = list(make_agent(FakeLLM()).stream(QUESTION))
    kinds = [e.kind for e in events]
    assert kinds[0] == "step" and "token" in kinds and kinds[-1] == "answer"
    assert events[-1].answer is not None and events[-1].answer.text == GOOD


def test_closing_the_stream_stops_the_work(make_agent, index: Index) -> None:
    release = threading.Event()
    retrieve = index.retrieve

    def blocked(request: RetrievalRequest) -> list[SearchHit]:
        release.wait(5)
        return retrieve(request)

    index.retrieve = blocked
    llm = FakeLLM()
    stream = make_agent(llm).stream(QUESTION.model_copy(update={"session_id": "s"}))
    next(stream)
    threading.Timer(0.1, release.set).start()
    stream.close()
    for thread in threading.enumerate():
        if thread.name == "arxiv-scaled-agent":
            thread.join(5)
    # Only the route call ran. No grade, no answer, and no memory.
    assert len(llm.requests) == 1
    assert make_agent.memory.history("s") == []


def test_stream_raises_errors_of_the_worker(make_agent, index: Index) -> None:
    def broken(request: RetrievalRequest) -> list[SearchHit]:
        raise NotFoundError("No index.", "Ingest.")

    index.retrieve = broken
    with pytest.raises(NotFoundError):
        list(make_agent().stream(QUESTION))


def test_follow_up_uses_the_thread_and_threads_can_be_deleted(make_agent, index: Index) -> None:
    agent = make_agent()
    agent.ask(QUESTION.model_copy(update={"session_id": "s"}))
    agent.ask(AskRequest(question="Does it lose accuracy?", session_id="s"))
    assert index.requests[-1].query == f"{QUESTION.question} Does it lose accuracy?"
    store = make_agent.memory
    assert [t.role for t in store.history("s")] == ["user", "assistant"] * 2
    assert store.history("s", limit=1)[0].role == "assistant"
    assert store.sessions() == ["s"]
    assert store.clear("s") == 4
    assert store.sessions() == []


def test_summary_and_comparison_cells_are_cited(make_agent, index: Index, make_paper) -> None:
    index.chunks.append(
        Chunk.build(make_paper("2601.00002"), 0, "We propose a method that results in a gain.")
    )
    table = make_agent().compare(["2601.00001", "arXiv:2601.00002"])
    assert table.aspects == ("problem", "method", "data", "results", "limits")
    assert all(len(row) == 2 for row in table.rows)
    method = table.rows[1][1]
    cited = {c.marker: c for c in table.citations}
    assert cited[method.markers[0]].arxiv_id == "2601.00002"
    assert f"[{method.markers[0]}]" in method.text
    assert table.rows[4][0].text == "Not found in the indexed text."
    assert [c.marker for c in table.citations] == list(range(1, len(table.citations) + 1))
    assert make_agent().summarize("2601.00001").arxiv_ids == ("2601.00001",)
    with pytest.raises(NotFoundError, match=r"2601\.00009"):
        make_agent().summarize("2601.00009")


def test_container_builds_the_agent(container: Container, index: Index) -> None:
    for kind, name, target in (
        ("generator", "extractive", "agent.generate:build_extractive"),
        ("memory", "sqlite", "agent.memory:build"),
        ("agent", "langgraph", "agent.graph:build"),
        ("telemetry", "noop", "core.telemetry:build"),
    ):
        container.registry.register(kind, name, f"arxiv_scaled.{target}")
    container._instances |= {"retriever": index, "vector_store": index}
    assert container.agent().ask(QUESTION).status is AnswerStatus.ANSWERED
    assert container.analyst() is container.agent()


def test_extractive_abstains_when_only_common_words_match(make_paper):
    text = "Five takeaways: the training recipe tags every action."
    hit = SearchHit(chunk=Chunk.build(make_paper(), 0, text), score=1.0)
    question = "What is the best recipe for sourdough bread?"
    answer = generate.ExtractiveGenerator().generate(question, [hit])
    assert answer.status is AnswerStatus.ABSTAINED
