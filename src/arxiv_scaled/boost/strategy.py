"""The program plans, checks, and decides. The model only does small tasks."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import SecretStr

from arxiv_scaled.agent.citations import check as check_citations
from arxiv_scaled.agent.citations import citation
from arxiv_scaled.agent.generate import abstain
from arxiv_scaled.agent.safety import escape, neutralize_references, passages, sanitize_output
from arxiv_scaled.agent.text import terms
from arxiv_scaled.boost import checker, evidence, planner, probe, tools
from arxiv_scaled.boost.ask import DATA_RULE, choose, fill
from arxiv_scaled.boost.client import SmallModel
from arxiv_scaled.boost.store import BoostStore
from arxiv_scaled.core.errors import ConfigError, LLMError
from arxiv_scaled.core.models import (
    Answer,
    AnswerStatus,
    AskRequest,
    EscalationSummary,
    ModelProfile,
    Procedure,
    RetrievalRequest,
    SearchHit,
    TraceStep,
    Turn,
)
from arxiv_scaled.core.ports import Clock, Reranker, Retriever, UsageLedger
from arxiv_scaled.core.settings import BoostSettings, Settings

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

UNKNOWN = "UNKNOWN"
_YES_NO = ("yes", "no")
_CLOSED_SYSTEM = (
    f"Answer from your own knowledge with a few words only. If you are not sure, write {UNKNOWN}."
)
_EVIDENCE_SYSTEM = (
    "Answer the question from the evidence. Give the answer with a few words only. "
    f"If the evidence does not answer, write {UNKNOWN}. {DATA_RULE}"
)
_PLAIN_SYSTEM = (
    "Answer the question from the passages. After each claim, put the passage number in "
    f"brackets, such as [1]. If the passages do not answer, write {UNKNOWN}. {DATA_RULE}"
)
_APPLIES_SYSTEM = f"Say if a method fits a question. {DATA_RULE}"


def _key(answer: str) -> str:
    words = answer.casefold().strip(" .\"'").split()
    return " ".join(w for w in words if w not in ("a", "an", "the"))


def _is_unknown(answer: str) -> bool:
    return not _key(answer) or UNKNOWN.casefold() in answer.casefold()


def _same(first: str, second: str) -> bool:
    one, two = _key(first), _key(second)
    return bool(one and two) and (f" {one} " in f" {two} " or f" {two} " in f" {one} ")


# One hit for each line, with the chunk ID of its passage.
def _units(hits: Sequence[SearchHit], lines: Sequence[evidence.Line]) -> list[SearchHit]:
    units = []
    for line in lines:
        hit = hits[line.number - 1]
        chunk = hit.chunk.model_copy(update={"text": line.text})
        units.append(hit.model_copy(update={"chunk": chunk}))
    return units


@dataclass(frozen=True)
class Candidate:
    answer: str
    support: float = 0.0
    hit: SearchHit | None = None


@dataclass
class Run:
    emit: Callable[[TraceStep], None] | None
    trace: list[TraceStep] = field(default_factory=list)
    # Every retrieved passage. The citation marker is the position plus one.
    hits: list[SearchHit] = field(default_factory=list)

    def log(
        self,
        name: str,
        input: str = "",
        output: str = "",
        check: str = "",
        passed: bool | None = None,
    ) -> None:
        step = TraceStep(name=name, input=input, output=output, check=check, passed=passed)
        self.trace.append(step)
        if self.emit:
            self.emit(step)

    def number(self, hit: SearchHit) -> int:
        for position, known in enumerate(self.hits, start=1):
            if known.chunk.chunk_id == hit.chunk.chunk_id:
                return position
        self.hits.append(hit)
        return len(self.hits)


@dataclass(frozen=True)
class Solved:
    """One step of a plan. best is None when no evidence is relevant."""

    best: Candidate | None
    lines: tuple[evidence.Line, ...] = ()


class BoostReasoner:
    def __init__(
        self,
        settings: Settings,
        model: SmallModel,
        store: BoostStore,
        retriever: Retriever,
        clock: Clock,
        ledger: UsageLedger,
        reranker: Reranker | None = None,
        nli: checker.NliModel | None = None,
        larger: SmallModel | None = None,
    ) -> None:
        self._settings = settings
        self._options: BoostSettings = settings.boost
        self._model = model
        self._larger = larger
        self._store = store
        self._retriever = retriever
        self._clock = clock
        self._ledger = ledger
        self._reranker = reranker if self._options.checker == "rerank" else None
        self._checker: checker.Checker = checker.lexical
        if self._reranker:
            self._checker = checker.rerank_checker(self._reranker)
        elif self._options.checker == "nli" and nli:
            self._checker = checker.nli_checker(nli)

    def _scorer(self, hits: Sequence[SearchHit]) -> evidence.Scorer:
        reranker = self._reranker
        if reranker is None:
            return evidence.overlap_scores

        def score(question: str, lines: Sequence[evidence.Line]) -> list[float]:
            units = _units(hits, lines)
            ranked = reranker.rerank(question, units, len(units))
            by_text = {hit.chunk.text: hit.score for hit in ranked}
            return [by_text.get(line.text, 0.0) for line in lines]

        return score

    # Profile and procedures

    def probe(self, refresh: bool = False) -> ModelProfile:
        digest = self._model.digest()
        stored = self._store.profile(self._model.model, digest)
        if stored and not refresh:
            return stored
        profile = probe.probe(self._model, digest)
        if stored:
            profile = profile.model_copy(update={"threshold": stored.threshold})
        self._store.save_profile(profile)
        return profile

    def calibrate(self, examples: Sequence[tuple[float, bool]]) -> float:
        threshold = probe.calibrate(list(examples))
        self._store.save_profile(self.probe().model_copy(update={"threshold": threshold}))
        return threshold

    def procedures(self) -> list[Procedure]:
        return self._store.procedures()

    def add_procedure(self, name: str, applies_when: str, steps: str) -> Procedure:
        return self._store.add_procedure(name, applies_when, steps, source="user")

    def remove_procedure(self, procedure_id: str) -> bool:
        return self._store.remove_procedure(procedure_id)

    def approve_procedure(self, procedure_id: str) -> bool:
        return self._store.approve_procedure(procedure_id)

    def escalations(self) -> EscalationSummary:
        return self._store.escalations()

    def evidence_retention(
        self, question: str, hits: Sequence[SearchHit], answers: Sequence[str]
    ) -> bool:
        run = Run(None)
        lines = evidence.split([(run.number(hit), hit) for hit in hits])
        profile = self._profile(run)
        return evidence.retains(self._shape(run, question, lines, profile, ()), answers)

    def _profile(self, run: Run) -> ModelProfile:
        if self._options.probe:
            profile = self.probe()
        else:
            profile = ModelProfile(
                model=self._model.model,
                json_reliability=0,
                passage_use=0,
                distraction=1,
                order_bias=1,
                context_chars=self._options.evidence_chars * 2,
            )
        run.log(
            "profile",
            profile.model,
            f"passage use {profile.passage_use:.2f}, distraction {profile.distraction:.2f}, "
            f"order bias {profile.order_bias:.2f}",
            "strong model, plain path" if profile.strong else "weak model, assisted path",
        )
        return profile

    # Steps

    def _retrieve(self, run: Run, request: AskRequest, query: str) -> list[tuple[int, SearchHit]]:
        limit = min(request.top_k or self._settings.retrieval.top_k, self._options.max_passages)
        hits = self._retriever.retrieve(
            RetrievalRequest(
                query=query[:4000], top_k=limit, filter=request.filter, options=request.options
            )
        )
        numbered = [(run.number(hit), hit) for hit in hits]
        run.log("retrieve", query, f"passages {[number for number, _ in numbered]}")
        return numbered

    def _shape(
        self,
        run: Run,
        question: str,
        lines: Sequence[evidence.Line],
        profile: ModelProfile,
        spans: Sequence[evidence.Line],
    ) -> list[evidence.Line]:
        if not self._options.shaping:
            return list(lines)
        budget = self._options.evidence_chars
        if profile.context_chars:
            budget = min(budget, max(600, profile.context_chars // 2))
        return evidence.shape(
            question,
            lines,
            budget,
            position=profile.best_position,
            scorer=self._scorer(run.hits),
            spans=spans,
        )

    def _gather(
        self,
        run: Run,
        question: str,
        numbered: Sequence[tuple[int, SearchHit]],
        profile: ModelProfile,
    ) -> tuple[list[evidence.Line], list[evidence.Line]]:
        """Returns the shaped evidence and the verified spans. No evidence means not relevant."""
        spans: list[evidence.Line] = []
        if self._options.isolation:
            relevant = []
            for number, hit in numbered:
                reply, span = evidence.extract(
                    self._model, question, hit, self._options.constrained
                )
                run.log(
                    "extract",
                    f"passage {number}",
                    reply,
                    "span is in the passage" if span else "no verified span",
                    span is not None,
                )
                if span:
                    spans.append(evidence.Line(number, span))
                    relevant.append((number, hit))
        else:
            wanted = set(terms(question))
            relevant = [(n, h) for n, h in numbered if wanted & set(terms(h.chunk.text))]
        lines = evidence.split(relevant)
        shaped = self._shape(run, question, lines, profile, spans)
        if shaped:
            run.log(
                "shape",
                f"{len(lines)} sentences",
                evidence.render(shaped),
                f"{len(shaped)} kept",
            )
        return shaped, spans

    def _methods(self, run: Run, question: str) -> str:
        if not self._options.procedures:
            return ""
        wanted = set(terms(question))
        ranked = sorted(
            (
                (len(wanted & set(terms(f"{p.name} {p.applies_when}"))), p.procedure_id, p)
                for p in self._store.procedures()
                # A learned procedure waits for the approval of a user.
                if p.source != "checked"
            ),
            key=lambda item: (-item[0], item[1]),
        )
        selected = []
        for overlap, _, procedure in ranked[:3]:
            if not overlap:
                break
            verdict, _ = choose(
                self._model,
                _APPLIES_SYSTEM,
                f"<question>{escape(question)}</question>\n"
                f"<when>{escape(procedure.applies_when)}</when>\nDoes the method fit?",
                _YES_NO,
                constrained=self._options.constrained,
            )
            run.log("procedure", procedure.name, verdict or "no decision", procedure.source)
            if verdict == "yes":
                selected.append(f"Method: {escape(procedure.steps)}")
        return "".join(f"{text}\n" for text in selected[:2])

    def _sample(
        self,
        run: Run,
        model: SmallModel,
        question: str,
        kind: planner.Kind,
        prompt: str,
        samples: int,
    ) -> list[str]:
        if kind == "yes_no":
            verdict, probability = choose(
                model,
                _EVIDENCE_SYSTEM,
                prompt,
                _YES_NO,
                constrained=self._options.constrained,
            )
            run.log("choose", question, verdict or "no decision", f"probability {probability:.2f}")
            return [verdict] if verdict else []
        replies = []
        for index in range(samples):
            reply = fill(
                model,
                _EVIDENCE_SYSTEM,
                prompt,
                "answer",
                constrained=self._options.constrained,
                temperature=0.0 if index == 0 else 0.7,
            )
            run.log("answer", question, reply, f"sample {index + 1} of {samples}")
            replies.append(reply)
        return [reply for reply in replies if not _is_unknown(reply)]

    def _support(self, question: str, answer: str, units: Sequence[SearchHit]) -> Candidate:
        if not self._options.check:
            return Candidate(answer, 1.0, units[0] if units else None)
        support, hit = checker.best_support(self._checker, question, answer, units)
        return Candidate(answer, support, hit)

    def _select(
        self, run: Run, question: str, answers: list[str], units: Sequence[SearchHit]
    ) -> Candidate | None:
        if not answers:
            return None
        groups = Counter(_key(answer) for answer in answers)
        scored = []
        for key, count in groups.items():
            answer = next(a for a in answers if _key(a) == key)
            candidate = self._support(question, answer, units)
            rank = 0.75 * candidate.support + 0.25 * count / len(answers)
            run.log("check", answer, f"support {candidate.support:.2f}", f"agreement {count}")
            scored.append((rank, candidate))
        return max(scored, key=lambda item: item[0])[1]

    def _step(
        self,
        run: Run,
        request: AskRequest,
        step: planner.Step,
        question: str,
        profile: ModelProfile,
        threshold: float,
    ) -> Solved:
        numbered = self._retrieve(run, request, question)
        if self._options.tools:
            for number, hit in numbered:
                if found := tools.lookup(question, hit.chunk.text):
                    value, row = found
                    run.log("table lookup", question, value, row, True)
                    line = evidence.Line(number, row)
                    return Solved(Candidate(value, 1.0, _units(run.hits, [line])[0]), (line,))
        shaped, spans = self._gather(run, question, numbered, profile)
        if not shaped:
            return Solved(None)
        units = _units(run.hits, shaped)
        samples = self._options.samples
        if min(profile.passage_use, profile.json_reliability) >= 0.9:
            samples = 1
        prompt = (
            f"{self._methods(run, question)}<evidence>\n{evidence.render(shaped)}\n</evidence>\n"
            f"Question: {escape(question)}"
        )
        if step.kind == "list" and spans:
            # The program merges the items, so the model never has to.
            items = list(dict.fromkeys(span.text for span in spans))
            support = min(self._support(question, item, units).support for item in items)
            merged = Candidate("; ".join(items), support, _units(run.hits, spans[:1])[0])
            return Solved(merged, tuple(shaped))
        answers = self._sample(run, self._model, question, step.kind, prompt, samples)
        best = self._select(run, question, answers, units)
        if (best is None or best.support < threshold) and spans and step.kind == "fact":
            # A verified span is a copy of the source, so it needs no second check of its words.
            span_units = _units(run.hits, spans)
            picked = max(span_units, key=lambda unit: checker.coverage(question, unit.chunk.text))
            copied = Candidate(picked.chunk.text, 1.0, picked)
            if checker.coverage(question, picked.chunk.text) > 0:
                run.log("span", question, copied.answer, "copied from the passage", True)
                best = copied
        return Solved(best, tuple(shaped))

    # Answers

    def _closed(self, run: Run, question: str, kind: planner.Kind) -> str | None:
        if kind == "yes_no":
            reply, _ = choose(
                self._model,
                _CLOSED_SYSTEM,
                f"Question: {escape(question)}",
                _YES_NO,
                constrained=self._options.constrained,
            )
        else:
            reply = fill(
                self._model,
                _CLOSED_SYSTEM,
                f"Question: {escape(question)}",
                "answer",
                constrained=self._options.constrained,
            )
        answer = None if reply is None or _is_unknown(reply) else reply
        run.log("closed book", question, reply or "no decision", "no evidence was given")
        return answer

    def _cited(
        self,
        run: Run,
        parts: Sequence[tuple[str, Candidate]],
        support: float,
        origin: str = "evidence",
    ) -> Answer:
        text, citations = [], {}
        for label, candidate in parts:
            assert candidate.hit is not None  # noqa: S101 - support above zero has a passage
            number = run.number(candidate.hit)
            clean = sanitize_output(neutralize_references(candidate.answer), run.hits)
            text.append(f"{label}{clean.rstrip(' .')} [{number}].")
            citations[number] = citation(number, run.hits[number - 1], candidate.hit.chunk.text)
        prefix = (
            "From model memory, and a passage supports it: " if origin == "model_memory" else ""
        )
        return Answer.model_validate(
            {
                "status": AnswerStatus.ANSWERED,
                "text": prefix + " ".join(text),
                "citations": tuple(citations[n] for n in sorted(citations)),
                "sources": tuple(run.hits),
                "support_score": support,
                "origin": origin,
            }
        )

    def _memory_only(self, run: Run, answer: str) -> Answer:
        clean = sanitize_output(neutralize_references(answer))
        return Answer(
            status=AnswerStatus.ANSWERED,
            text=f"From model memory, not checked, because no indexed passage answers it: {clean}",
            sources=tuple(run.hits),
            origin="model_memory",
        )

    def _gate(
        self,
        run: Run,
        question: str,
        kind: planner.Kind,
        solved: Solved,
        threshold: float,
    ) -> Answer | None:
        """Retrieval must not replace a correct answer with a wrong one."""
        best = solved.best
        accepted = best if best and best.support >= threshold and best.hit else None
        if not self._options.gate:
            return self._cited(run, [("", accepted)], accepted.support) if accepted else None
        closed = self._closed(run, question, kind)
        if best is None and not solved.lines:
            run.log("gate", question, "no relevant evidence", passed=closed is not None)
            return self._memory_only(run, closed) if closed else None
        units = _units(run.hits, solved.lines)
        memory = self._support(question, closed, units) if closed else None
        # The closed-book answer wins only when the passages support it better.
        keep = memory and memory.hit and memory.support >= threshold
        if keep and memory and accepted:
            keep = not _same(memory.answer, accepted.answer) and memory.support > accepted.support
        if keep and memory:
            run.log("gate", question, "kept the closed-book answer", passed=True)
            return self._cited(run, [("", memory)], memory.support, "model_memory")
        if accepted:
            run.log("gate", question, "kept the evidence answer", passed=True)
            return self._cited(run, [("", accepted)], accepted.support)
        run.log("gate", question, "no answer passed the check", passed=False)
        return None

    def _plain(self, run: Run, request: AskRequest, question: str) -> Answer:
        numbered = self._retrieve(run, request, question)
        if not numbered:
            return abstain("No passage matched the question.")
        hits = [hit for _, hit in numbered]
        reply = self._model.generate(
            _PLAIN_SYSTEM,
            f"{passages(hits)}\nQuestion: {escape(question)}",
            max_tokens=600,
        ).text
        run.log("answer", question, reply, "one call with all passages")
        if UNKNOWN in reply:
            return abstain("The model found no answer in the passages.", hits)
        checked = check_citations(sanitize_output(reply, hits), hits, self._options.check)
        if not checked.citations:
            return abstain("No claim of the model passed the citation check.", hits)
        return Answer(
            status=AnswerStatus.ANSWERED,
            text=checked.text,
            citations=checked.citations,
            sources=tuple(hits),
            support_score=checked.support_score,
            unsupported_claims=checked.unsupported,
        )

    def _escalate(
        self, run: Run, question: str, kind: planner.Kind, solved: Solved, threshold: float
    ) -> tuple[Answer | None, float, bool, bool]:
        """Returns the answer, the cost, whether the cost is known, and whether a call ran."""
        lines = solved.lines or tuple(
            evidence.split([(n, hit) for n, hit in enumerate(run.hits, start=1)])
        )
        if self._larger is None or not lines:
            return None, 0.0, True, False
        budget = self._settings.llm.daily_budget_usd
        if budget is not None and not self._within(budget):
            run.log("escalate", question, "not sent", "the daily budget is used up", False)
            return None, 0.0, True, False
        prompt = f"<evidence>\n{evidence.render(lines)}\n</evidence>\nQuestion: {escape(question)}"
        try:
            reply = self._larger.generate(_EVIDENCE_SYSTEM, prompt, max_tokens=200)
        except LLMError as error:
            run.log("escalate", self._larger.model, error.fault, "the call failed", False)
            return None, 0.0, True, True
        text = reply.text
        if kind == "yes_no":
            text = text.strip().split()[0].strip(".,").casefold() if text.strip() else ""
        candidate = None
        if not _is_unknown(text):
            candidate = self._support(question, text, _units(run.hits, lines))
        passed = bool(candidate and candidate.hit and candidate.support >= threshold)
        run.log(
            "escalate",
            self._larger.model,
            reply.text,
            f"support {candidate.support:.2f}" if candidate else "no answer",
            passed,
        )
        answer = None
        if candidate and passed:
            answer = self._cited(run, [("", candidate)], candidate.support)
        return answer, reply.cost_usd, reply.cost_known, True

    # A call with an unknown price could already have used the budget.
    def _within(self, budget: float) -> bool:
        midnight = self._clock.now().replace(hour=0, minute=0, second=0, microsecond=0)
        spent = self._ledger.summary(midnight)
        return not spent.unpriced_calls and spent.cost_usd < budget

    def _learn(self, question: str, plan: planner.Plan) -> None:
        steps = " ".join(
            f"{number}. Find: {step.question}" for number, step in enumerate(plan.steps, start=1)
        )
        self._store.add_procedure(
            f"Worked plan: {question[:60]}",
            f"The question has the same form as: {question[:200]}",
            steps,
            source="checked",
        )

    def solve(
        self,
        request: AskRequest,
        history: Sequence[Turn] = (),
        on_step: Callable[[TraceStep], None] | None = None,
    ) -> Answer:
        run = Run(on_step)
        question = " ".join(request.question.split())
        previous = next((t.content for t in reversed(history) if t.role == "user"), "")
        if previous and planner.refers_back(question):
            question = f"{question} (Earlier question: {previous[:500]})"
            run.log("follow-up", request.question, question)

        if self._options.tools and (done := tools.compute(question)):
            name, result = done
            run.log(name, question, result, "computed by the program", True)
            computed = Answer(
                status=AnswerStatus.ANSWERED, text=result, origin="tool", support_score=1.0
            )
            return self._finish(run, computed, request)

        profile = self._profile(run)
        if profile.strong:
            plain = self._plain(run, request, question)
            if plain.status is AnswerStatus.ABSTAINED and self._options.gate:
                closed = self._closed(run, question, planner.kind_of(question))
                plain = self._memory_only(run, closed) if closed else plain
            return self._finish(run, plain, request)
        threshold = self._options.threshold
        if profile.threshold is not None:
            threshold = profile.threshold

        plan = planner.plan(question) if self._options.planner else planner.single(question)
        run.log("plan", question, " | ".join(s.question for s in plan.steps), plan.kind)
        results: list[Solved] = []
        for step in plan.steps:
            filled = step.question
            for number, earlier in enumerate(results, start=1):
                if earlier.best:
                    filled = filled.replace(f"{{{number}}}", earlier.best.answer)
            solved = self._step(run, request, step, filled, profile, threshold)
            results.append(solved)
            # A later step cannot run on a blank that no evidence filled.
            unfilled = not solved.best or solved.best.support < threshold
            if plan.kind == "multi_hop" and unfilled:
                break

        escalated, cost, cost_known = False, 0.0, True
        answer: Answer | None = None
        if plan.kind == "compare":
            parts = [
                (f"{step.label}: ", result.best)
                for step, result in zip(plan.steps, results, strict=True)
                if result.best and result.best.hit and result.best.support >= threshold
            ]
            if len(parts) == len(plan.steps):
                answer = self._cited(run, parts, min(c.support for _, c in parts))
        elif len(results) == len(plan.steps):
            answer = self._gate(run, filled, plan.steps[-1].kind, results[-1], threshold)
        elif not results[-1].lines:
            # The plan stopped early with no relevant passage, so the gate still applies.
            kind = planner.kind_of(question)
            answer = self._gate(run, question, kind, results[-1], threshold)
        if answer is None:
            answer, cost, cost_known, escalated = self._escalate(
                run, question, planner.kind_of(question), results[-1], threshold
            )
        if answer is None:
            answer = abstain("No answer passed the check against the indexed papers.", run.hits)
        elif (
            self._options.learn
            and self._options.check
            and len(plan.steps) > 1
            and answer.citations
            and (answer.support_score or 0) >= threshold
        ):
            self._learn(question, plan)
        return self._finish(run, answer, request, escalated, cost, cost_known)

    def _finish(
        self,
        run: Run,
        answer: Answer,
        request: AskRequest,
        escalated: bool = False,
        cost: float = 0.0,
        cost_known: bool = True,
    ) -> Answer:
        accepted = escalated and answer.status is AnswerStatus.ANSWERED
        self._store.record_question(self._clock.now(), escalated, accepted, cost, cost_known)
        return answer.model_copy(
            update={
                "trace": tuple(run.trace),
                "steps": tuple(f"{s.name}: {s.check or s.output}"[:300] for s in run.trace),
                "provider": "boost",
                "model": self._model.model,
            }
        )

    def close(self) -> None:
        self._model.close()
        if self._larger:
            self._larger.close()


def build(container: "Container") -> BoostReasoner:
    settings = container.settings
    options = settings.boost
    llm = settings.llm

    def small(api: str, name: str, base_url: str | None, key: SecretStr | None) -> SmallModel:
        default = "http://127.0.0.1:11434" if api == "ollama" else llm.openai_base_url
        secret = key or (llm.openai_api_key if api == "openai" and base_url is None else None)
        return SmallModel(
            api,
            name,
            base_url or default,
            secret.get_secret_value() if secret else None,
            llm,
            container.usage(),
            container.clock(),
            options.context_tokens,
            options.timeout_seconds,
        )

    model = options.model or llm.model
    if not model:
        raise ConfigError(
            "The boost layer has no model.",
            "Set ARXIV_SCALED_BOOST__MODEL to a model name, for example qwen3.5:0.8b.",
        )
    larger = None
    if options.escalation_model:
        larger = small(
            options.escalation_api,
            options.escalation_model,
            options.escalation_base_url,
            options.escalation_api_key,
        )
    nli = None
    if options.checker == "nli":
        nli = checker.onnx_nli(
            options.nli_model,
            options.nli_file,
            str(settings.model_cache_dir),
            settings.embed.threads,
        )
    return BoostReasoner(
        settings,
        small(options.api, model, options.base_url, options.api_key),
        BoostStore(container.database()),
        container.retriever(),
        container.clock(),
        container.usage(),
        container.reranker() if options.checker == "rerank" else None,
        nli,
        larger,
    )
