"""The boost reasoner behind the research agent port."""

import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Literal, cast

from arxiv_scaled.core.models import (
    AgentEvent,
    Answer,
    AnswerStatus,
    AskRequest,
    PaperTable,
    TraceStep,
    Turn,
)
from arxiv_scaled.core.ports import Clock, ConversationMemory, PaperAnalyst, ReasoningStrategy

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


class _Cancelled(Exception):
    pass


class BoostAgent:
    def __init__(
        self,
        reasoner: ReasoningStrategy,
        memory: ConversationMemory,
        clock: Clock,
        history_turns: int,
        analyst: Callable[[], PaperAnalyst],
    ) -> None:
        self._reasoner = reasoner
        self._memory = memory
        self._clock = clock
        self._history_turns = history_turns
        self._analyst = analyst

    def _remember(self, session_id: str, role: Literal["user", "assistant"], text: str) -> None:
        self._memory.append(
            Turn(session_id=session_id, role=role, content=text, created_at=self._clock.now())
        )

    def _run(self, request: AskRequest, on_step: Callable[[TraceStep], None] | None) -> Answer:
        session, turns = request.session_id, self._history_turns
        history = self._memory.history(session, turns) if session and turns else []
        answer = self._reasoner.solve(request, history, on_step)
        if session:
            self._remember(session, "user", request.question)
            self._remember(session, "assistant", answer.text)
        return answer

    def ask(self, request: AskRequest) -> Answer:
        return self._run(request, None)

    def stream(self, request: AskRequest) -> Iterator[AgentEvent]:
        """Closing the iterator cancels the work before the next step."""
        events: queue.Queue[AgentEvent | Exception | None] = queue.Queue()
        cancel = threading.Event()

        def on_step(step: TraceStep) -> None:
            if cancel.is_set():
                raise _Cancelled
            events.put(AgentEvent(kind="step", text=f"{step.name}: {step.check or step.output}"))

        def work() -> None:
            try:
                answer = self._run(request, on_step)
                if answer.status is AnswerStatus.ANSWERED:
                    events.put(AgentEvent(kind="token", text=answer.text))
                events.put(AgentEvent(kind="answer", answer=answer))
            except _Cancelled:
                pass
            except Exception as error:  # noqa: BLE001 - the reader thread raises it again
                events.put(error)
            finally:
                events.put(None)

        worker = threading.Thread(target=work, name="arxiv-scaled-boost", daemon=True)
        worker.start()
        try:
            while (item := events.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            cancel.set()
            # A model call that is in progress ends by its own timeout.
            worker.join(timeout=1.0)

    # Tables need many questions for each paper, which the default workflow already does.
    def compare(self, arxiv_ids: Sequence[str]) -> PaperTable:
        return self._analyst().compare(arxiv_ids)

    def summarize(self, arxiv_id: str) -> PaperTable:
        return self._analyst().summarize(arxiv_id)


def build(container: "Container") -> BoostAgent:
    return BoostAgent(
        container.reasoner(),
        container.memory(),
        container.clock(),
        container.settings.agent.history_turns,
        lambda: cast(PaperAnalyst, container.registry.create("agent", "langgraph", container)),
    )
