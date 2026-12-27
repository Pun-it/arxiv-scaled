import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ArxivScaledError, ConfigError
from arxiv_scaled.core.models import (
    CompositionReport,
    DevCase,
    PipelineScore,
    RetrievalRequest,
)
from arxiv_scaled.core.ports import RetrievalStrategy
from arxiv_scaled.strategies.compress import answer_retention
from arxiv_scaled.strategies.pipeline import TRANSFORMS, Pipeline

logger = logging.getLogger(__name__)

_SAMPLES = 2000
_CONFIDENCE = 0.95


def ndcg(found: Sequence[str], relevant: Sequence[str], k: int) -> float:
    ranked = list(dict.fromkeys(found))[:k]
    gain = sum(1 / math.log2(n + 2) for n, paper in enumerate(ranked) if paper in relevant)
    ideal = sum(1 / math.log2(n + 2) for n in range(min(len(set(relevant)), k)))
    return gain / ideal if ideal else 0.0


# Paired bootstrap: the same resampled cases for both pipelines.
def beats(new: Sequence[float], old: Sequence[float]) -> bool:
    difference = np.asarray(new) - np.asarray(old)
    picks = np.random.default_rng(0).integers(0, len(difference), (_SAMPLES, len(difference)))
    return bool((difference[picks].mean(axis=1) > 0).mean() >= _CONFIDENCE)


def _check_split(cases: Sequence[DevCase]) -> None:
    if not cases:
        raise ConfigError("The development set is empty.", "Give one or more cases.")
    other = sorted({case.split for case in cases if case.split != "dev"})
    if other:
        raise ConfigError(
            f"The composer refuses the split '{other[0]}'. A search on test data makes "
            "the test score useless.",
            'Give cases with "split": "dev" only.',
        )


class Composer:
    """Tries complete pipelines on the development set within a fixed budget."""

    def __init__(self, container: Container) -> None:
        self._container = container
        self._stages: dict[str, RetrievalStrategy] = {}

    # One JSON object on each line.
    def load_cases(self, path: Path) -> list[DevCase]:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            cases = [DevCase.model_validate_json(line) for line in lines if line.strip()]
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            raise ConfigError(
                f"The file {path} is not a readable set of cases ({type(error).__name__}).",
                'Write one JSON object per line with "question", "relevant", and "split".',
            ) from error
        _check_split(cases)
        return cases

    def evaluate(self, stages: tuple[str, ...], cases: Sequence[DevCase]) -> PipelineScore:
        k = self._container.settings.retrieval.top_k
        scores: list[float] = []
        full: list[list[str]] = []
        texts: list[list[str]] = []
        answers: list[str] = []
        try:
            pipeline = Pipeline(self._container, stages, self._stages)
            plain = tuple(s for s in stages if s != "compress")
            whole = Pipeline(self._container, plain, self._stages) if plain != stages else None
            for case in cases:
                request = RetrievalRequest(query=case.question, top_k=k)
                hits = pipeline.retrieve(request)
                score = ndcg([h.chunk.arxiv_id for h in hits], case.relevant, k)
                if case.answer:
                    text = [h.chunk.text for h in hits]
                    before = [h.chunk.text for h in whole.retrieve(request)] if whole else text
                    full.append(before)
                    texts.append(text)
                    answers.append(case.answer)
                    present = case.answer.casefold() in " ".join(text).casefold()
                    score = (score + present) / 2
                scores.append(score)
        except ArxivScaledError as error:
            logger.warning("Pipeline %s failed: %s", "+".join(stages), error)
            return PipelineScore(stages=stages, error=str(error))
        return PipelineScore(
            stages=stages,
            score=float(np.mean(scores)),
            case_scores=tuple(scores),
            answer_retention=answer_retention(full, texts, answers),
        )

    def compose(self, cases: Sequence[DevCase]) -> CompositionReport:
        _check_split(cases)
        settings = self._container.settings.strategies
        names = settings.composer_stages
        sources = [n for n in names if n not in TRANSFORMS]
        if not sources:
            raise ConfigError(
                "No search stage is in the composer list.",
                "Add 'hybrid' to ARXIV_SCALED_STRATEGIES__COMPOSER_STAGES.",
            )
        tried: dict[tuple[str, ...], PipelineScore] = {}
        baseline = self.evaluate((sources[0],), cases)
        tried[baseline.stages] = baseline
        best = baseline

        def attempt(stages: tuple[str, ...]) -> None:
            nonlocal best
            if stages in tried or len(tried) >= settings.composer_budget:
                return
            result = tried[stages] = self.evaluate(stages, cases)
            if result.error is None and (
                best.error is not None or beats(result.case_scores, best.case_scores)
            ):
                best = result

        for source in sources[1:]:
            attempt((source,))
        # Grow the best pipeline. Each candidate runs complete, because gains do not add up.
        grown: tuple[str, ...] = ()
        while grown != best.stages and len(tried) < settings.composer_budget:
            grown = best.stages
            searches = [s for s in grown if s not in TRANSFORMS]
            changes = [s for s in grown if s in TRANSFORMS]
            for name in names:
                if name in grown:
                    continue
                if name in TRANSFORMS:
                    # Compression runs last, so that the rerank reads complete text.
                    added = sorted([*changes, name], key=("corrective", "late", "compress").index)
                    attempt((*searches, *added))
                else:
                    attempt((*searches, name, *changes))
        if best.error is not None:
            raise ConfigError(
                f"No pipeline could run. First fault: {baseline.error}",
                "Fix the fault, then run the composer again.",
            )
        return CompositionReport(
            best=best, baseline=baseline, tried=tuple(tried.values()), cases=len(cases)
        )

    def save(self, report: CompositionReport, path: Path) -> None:
        lines = [
            f"# Development score {report.best.score:.4f} on {report.cases} cases.",
            f"# Baseline {'+'.join(report.baseline.stages)}: {report.baseline.score:.4f}.",
            f"# Answer retention: {report.best.answer_retention}.",
            *(
                f"# Tried {'+'.join(t.stages)}: {'failed' if t.error else f'{t.score:.4f}'}."
                for t in report.tried
            ),
            "ARXIV_SCALED_RETRIEVAL__RETRIEVER=pipeline",
            f"ARXIV_SCALED_STRATEGIES__PIPELINE='{json.dumps(report.best.stages)}'",
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(container: Container) -> Composer:
    return Composer(container)
