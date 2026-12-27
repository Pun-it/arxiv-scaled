import queue
import threading
from collections.abc import Iterator, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from langgraph.graph import END, START, StateGraph

from arxiv_scaled.agent import nodes
from arxiv_scaled.agent.nodes import Cancelled, Deps, Run, State
from arxiv_scaled.agent.research import SUMMARY_ASPECTS, build_table
from arxiv_scaled.core.models import AgentEvent, Answer, AskRequest, PaperTable, Turn
from arxiv_scaled.core.ports import Clock, ConversationMemory, Telemetry, VectorStore

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


def build_graph(deps: Deps) -> Any:
    graph = StateGraph(State)
    for name in (
        "route",
        "rewrite",
        "retrieve",
        "grade",
        "refine",
        "give_up",
        "generate",
        "verify",
    ):
        graph.add_node(name, partial(getattr(nodes, name), deps))
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route", lambda state: END if "answer" in state else "rewrite", ["rewrite", END]
    )
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade", partial(nodes.after_grade, deps), ["generate", "refine", "give_up"]
    )
    graph.add_edge("refine", "retrieve")
    graph.add_edge("give_up", END)
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)
    return graph.compile()


class LangGraphAgent:
    def __init__(
        self,
        deps: Deps,
        memory: ConversationMemory,
        vectors: VectorStore,
        clock: Clock,
        telemetry: Telemetry,
    ) -> None:
        self._deps = deps
        self._memory = memory
        self._vectors = vectors
        self._clock = clock
        self._telemetry = telemetry
        self._graph = build_graph(deps)

    def _invoke(self, request: AskRequest, history: list[Turn], run: Run) -> Answer:
        # Each retry adds three graph steps.
        limit = 10 + 3 * self._deps.settings.agent.max_rewrites
        with self._telemetry.span("agent_ask"):
            state = self._graph.invoke(
                {"run": run, "request": request, "history": history},
                {"recursion_limit": limit},
            )
        answer: Answer = state["answer"]
        return answer.model_copy(update={"steps": tuple(run.steps)})

    def _remember(self, session_id: str, role: Literal["user", "assistant"], text: str) -> None:
        self._memory.append(
            Turn(session_id=session_id, role=role, content=text, created_at=self._clock.now())
        )

    def _run(self, request: AskRequest, run: Run) -> Answer:
        turns = self._deps.settings.agent.history_turns
        history = (
            self._memory.history(request.session_id, turns) if request.session_id and turns else []
        )
        answer = self._invoke(request, history, run)
        # A cancelled question leaves no trace in the thread.
        run.check()
        if request.session_id:
            self._remember(request.session_id, "user", request.question)
            self._remember(request.session_id, "assistant", answer.text)
        self._telemetry.count("agent_answers_total", status=answer.status.value)
        return answer

    def ask(self, request: AskRequest) -> Answer:
        return self._run(request, Run())

    def stream(self, request: AskRequest) -> Iterator[AgentEvent]:
        """Closing the iterator cancels the work before the next step or token."""
        events: queue.Queue[AgentEvent | Exception | None] = queue.Queue()
        run = Run(emit=events.put)

        def work() -> None:
            try:
                answer = self._run(request, run)
                events.put(AgentEvent(kind="answer", answer=answer))
            except Cancelled:
                pass
            except Exception as error:  # noqa: BLE001 - the reader thread raises it again
                events.put(error)
            finally:
                events.put(None)

        worker = threading.Thread(target=work, name="arxiv-scaled-agent", daemon=True)
        worker.start()
        try:
            while (item := events.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            run.cancel.set()
            # A model call that is in progress ends by its own timeout.
            worker.join(timeout=1.0)

    def compare(self, arxiv_ids: Sequence[str]) -> PaperTable:
        return build_table(
            tuple(arxiv_ids),
            SUMMARY_ASPECTS,
            self._vectors,
            lambda request: self._invoke(request, [], Run()),
        )

    def summarize(self, arxiv_id: str) -> PaperTable:
        return self.compare((arxiv_id,))


def build(container: "Container") -> LangGraphAgent:
    generator = container.generator()
    deps = Deps(
        settings=container.settings,
        retriever=container.retriever(),
        generator=generator,
        fallback=container.registry.create("generator", "extractive", container),
        llm=container.llm(),
    )
    return LangGraphAgent(
        deps,
        container.memory(),
        container.vector_store(),
        container.clock(),
        container.telemetry(),
    )
