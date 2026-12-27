"""Classifier benchmark: primary group of real arXiv abstracts."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import Paper
from arxiv_scaled.core.ports import Classifier, TrainableClassifier
from arxiv_scaled.core.settings import Settings
from arxiv_scaled.evaluation.metrics import (
    bootstrap_statistic,
    expected_calibration_error,
    macro_f1,
)
from arxiv_scaled.evaluation.report import save_result
from arxiv_scaled.evaluation.runner import Progress, configure
from arxiv_scaled.evaluation.sample import TEST_WINDOW, TRAIN_WINDOW, fetch, group_of

_BATCH = 128


def score(
    truth: Sequence[str],
    predicted: Sequence[str],
    confidences: Sequence[float] | None,
    seed: int = 0,
) -> dict[str, Any]:
    labels = np.asarray(truth)
    guesses = np.asarray(predicted)
    correct = labels == guesses
    f1_low, f1_high = bootstrap_statistic(
        len(labels),
        lambda i: macro_f1(labels[i].tolist(), guesses[i].tolist()),
        samples=1000,
        seed=seed,
    )
    low, high = bootstrap_statistic(len(labels), lambda i: float(correct[i].mean()), seed=seed)
    return {
        "macro_f1": {"value": macro_f1(truth, predicted), "ci_low": f1_low, "ci_high": f1_high},
        "accuracy": {"value": float(correct.mean()), "ci_low": low, "ci_high": high},
        # None when the score of the method is not a probability.
        "expected_calibration_error": None
        if confidences is None
        else expected_calibration_error(confidences, correct.tolist()),
    }


def _predict(classifier: Classifier, papers: Sequence[Paper]) -> tuple[list[str], list[float]]:
    labels: list[str] = []
    scores: list[float] = []
    for start in range(0, len(papers), _BATCH):
        for found in classifier.classify(papers[start : start + _BATCH]):
            labels.append(found[0].label if found else "")
            scores.append(found[0].score if found else 0.0)
    return labels, scores


def run(
    base: Settings,
    work: Path,
    output: Path,
    command: str,
    seed: int = 0,
    train_per_group: int = 150,
    test_per_group: int = 75,
    progress: Progress = print,
) -> Path:
    settings = configure(base, work / "classifier", classify={"top_k": 1, "min_score": 0.0})
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    container = Container(settings)
    try:
        train = fetch(
            container, work / "arxiv_train.jsonl", TRAIN_WINDOW, train_per_group, progress
        )
        test = fetch(container, work / "arxiv_test.jsonl", TEST_WINDOW, test_per_group, progress)
        truth = [group_of(p.primary_category) for p in test]
        grouped = [
            p.model_copy(update={"primary_category": group_of(p.primary_category)}) for p in train
        ]
        results: dict[str, Any] = {}
        for name in ("tfidf", "linear", "embedding"):
            progress(f"classifier {name}")
            classifier = cast(Classifier, container.registry.create("classifier", name, container))
            if isinstance(classifier, TrainableClassifier):
                classifier.train(grouped)
            labels, confidences = _predict(classifier, test)
            if name == "embedding":
                # Zero-shot names a category and its score is a cosine, not a probability.
                results["zero_shot"] = score(truth, [group_of(c) for c in labels], None, seed)
            else:
                results[name] = score(truth, labels, confidences, seed)
    finally:
        container.close()
    return save_result(
        output,
        "classifier_arxiv",
        command=command,
        seed=seed,
        dataset={
            "name": "arXiv abstracts, primary group",
            "train": len(train),
            "test": len(test),
            "groups": sorted(set(truth)),
            "train_published": [min(p.published for p in train), max(p.published for p in train)],
            "test_published": [min(p.published for p in test), max(p.published for p in test)],
        },
        results=results,
    )
