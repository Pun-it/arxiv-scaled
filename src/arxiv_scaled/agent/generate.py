import math
import re
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from arxiv_scaled.agent.citations import check, citation
from arxiv_scaled.agent.prompts import PROMPT_VERSION, render
from arxiv_scaled.agent.safety import (
    escape,
    history_block,
    neutralize_references,
    passages,
    sanitize_output,
)
from arxiv_scaled.agent.text import sentences, terms
from arxiv_scaled.core.errors import ConfigError, LLMOutputError
from arxiv_scaled.core.models import (
    AgentEvent,
    Answer,
    AnswerStatus,
    LLMRequest,
    LLMResponse,
    LLMTask,
    SearchHit,
    Turn,
)
from arxiv_scaled.core.ports import LLMClient

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
ABSTAIN_TEXT = (
    "The indexed papers do not answer this question. Ingest more papers, or ask in other words."
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z])|\n")
MAX_SENTENCES = 4
_NEAR_BEST = 0.6


def abstain(reason: str, hits: Sequence[SearchHit] = (), **fields: object) -> Answer:
    return Answer.model_validate(
        {
            "status": AnswerStatus.ABSTAINED,
            "text": ABSTAIN_TEXT,
            "abstain_reason": reason,
            "sources": tuple(hits),
            **fields,
        }
    )


class LLMGenerator:
    def __init__(self, llm: LLMClient, verify: bool = True) -> None:
        self._llm = llm
        self._verify = verify

    def _request(
        self, question: str, hits: Sequence[SearchHit], history: Sequence[Turn]
    ) -> LLMRequest:
        return render(
            "answer",
            LLMTask.ANSWER,
            history=history_block(history),
            passages=passages(hits),
            question=escape(question),
        )

    def _answer(self, response: LLMResponse, hits: Sequence[SearchHit]) -> Answer:
        fields = {
            "provider": response.provider,
            "model": response.model,
            "usage": response.usage,
            "prompt_version": PROMPT_VERSION,
        }
        if INSUFFICIENT in response.text:
            return abstain("The model found no answer in the passages.", hits, **fields)
        checked = check(sanitize_output(response.text, hits), hits, self._verify)
        fields |= {
            "support_score": checked.support_score,
            "unsupported_claims": checked.unsupported,
        }
        if not checked.citations:
            return abstain("No claim of the model passed the citation check.", hits, **fields)
        return Answer.model_validate(
            {
                "status": AnswerStatus.ANSWERED,
                "text": checked.text,
                "citations": checked.citations,
                "sources": tuple(hits),
                **fields,
            }
        )

    def generate(
        self, question: str, hits: Sequence[SearchHit], history: Sequence[Turn] = ()
    ) -> Answer:
        if not hits:
            return abstain("No passage matched the question.")
        return self._answer(self._llm.complete(self._request(question, hits, history)), hits)

    def stream(
        self, question: str, hits: Sequence[SearchHit], history: Sequence[Turn] = ()
    ) -> Iterator[AgentEvent]:
        if not hits:
            yield AgentEvent(kind="answer", answer=abstain("No passage matched the question."))
            return
        buffer = ""
        for chunk in self._llm.stream(self._request(question, hits, history)):
            buffer += chunk.text
            # Only whole sentences go out, so that the sanitizer sees each link and tag.
            parts = _SENTENCE_BREAK.split(buffer)
            buffer = parts.pop()
            for part in parts:
                clean = sanitize_output(part, hits)
                if clean and INSUFFICIENT not in clean:
                    yield AgentEvent(kind="token", text=clean + " ")
            if chunk.response is not None:
                clean = sanitize_output(buffer, hits)
                if clean and INSUFFICIENT not in clean:
                    yield AgentEvent(kind="token", text=clean)
                yield AgentEvent(kind="answer", answer=self._answer(chunk.response, hits))
                return
        raise LLMOutputError("The model stream ended without a result.", "Ask the question again.")


class ExtractiveGenerator:
    """No LLM. Returns the sentences that share the most rare words with the question."""

    def generate(
        self, question: str, hits: Sequence[SearchHit], history: Sequence[Turn] = ()
    ) -> Answer:
        wanted = set(terms(question))
        candidates = [
            (number, sentence, set(terms(sentence)))
            for number, hit in enumerate(hits, start=1)
            for sentence in sentences(hit.chunk.text)
            if 5 <= len(sentence.split()) <= 80
        ]
        # A word that few sentences hold says more about which sentence answers.
        weight = {
            term: math.log(1 + len(candidates) / (1 + sum(term in c[2] for c in candidates)))
            for term in wanted
        }
        total = sum(weight.values()) or 1.0
        # One common word is not evidence, so a longer question needs two shared words.
        needed = min(2, len(wanted))
        scored = [
            (sum(weight[t] for t in wanted & words) / total, number, s, words)
            for number, s, words in candidates
            if needed and len(wanted & words) >= needed
        ]
        # A weak match beside a strong one is noise, not a second answer.
        floor = _NEAR_BEST * max((c[0] for c in scored), default=0.0)
        ranked = sorted((c for c in scored if c[0] >= floor), key=lambda c: -(c[0] + 0.05 / c[1]))
        chosen: list[tuple[int, str, set[str]]] = []
        for _, number, sentence, words in ranked:
            if all(len(words & other) / len(words | other) < 0.6 for _, _, other in chosen):
                chosen.append((number, sentence, words))
            if len(chosen) == MAX_SENTENCES:
                break
        if not chosen:
            return abstain(
                "No sentence in the passages shares enough words with the question.", hits
            )
        lines = []
        for number, sentence, _ in chosen:
            clean = sanitize_output(neutralize_references(sentence), hits).rstrip(" .")
            lines.append(f"{clean} [{number}].")
        first = {number: sentence for number, sentence, _ in reversed(chosen)}
        return Answer(
            status=AnswerStatus.ANSWERED,
            text=" ".join(lines),
            citations=tuple(citation(n, hits[n - 1], first[n]) for n in sorted(first)),
            sources=tuple(hits),
            provider="extractive",
            # Each sentence is a copy of the source text.
            support_score=1.0,
        )

    def stream(
        self, question: str, hits: Sequence[SearchHit], history: Sequence[Turn] = ()
    ) -> Iterator[AgentEvent]:
        answer = self.generate(question, hits, history)
        if answer.status is AnswerStatus.ANSWERED:
            yield AgentEvent(kind="token", text=answer.text)
        yield AgentEvent(kind="answer", answer=answer)


def build_llm(container: "Container") -> LLMGenerator:
    llm = container.llm()
    if llm is None:
        raise ConfigError(
            "The LLM answer generator has no LLM provider.",
            "Set ARXIV_SCALED_LLM__PROVIDER, or set ARXIV_SCALED_AGENT__GENERATOR=extractive.",
        )
    return LLMGenerator(llm, container.settings.agent.verify_citations)


def build_extractive(container: "Container") -> ExtractiveGenerator:
    return ExtractiveGenerator()
