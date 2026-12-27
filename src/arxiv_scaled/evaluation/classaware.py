"""Class-aware boost, off against on, as a title-to-abstract known-item test."""

import random
from pathlib import Path
from typing import Any

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import RetrievalOptions
from arxiv_scaled.core.settings import Settings
from arxiv_scaled.evaluation.metrics import paired_difference
from arxiv_scaled.evaluation.report import save_result
from arxiv_scaled.evaluation.runner import (
    Progress,
    configure,
    drop_query_cache,
    index_documents,
    per_query,
    search_run,
    summarize,
)
from arxiv_scaled.evaluation.sample import TEST_WINDOW, TRAIN_WINDOW, fetch

WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.4)


def run(
    base: Settings,
    work: Path,
    output: Path,
    command: str,
    seed: int = 0,
    train_per_group: int = 150,
    test_per_group: int = 75,
    dev_queries: int = 400,
    test_queries: int = 800,
    progress: Progress = print,
) -> Path:
    directory = work / "classaware"
    container = Container(configure(base, directory))
    try:
        papers = [
            *fetch(container, work / "arxiv_train.jsonl", TRAIN_WINDOW, train_per_group, progress),
            *fetch(container, work / "arxiv_test.jsonl", TEST_WINDOW, test_per_group, progress),
        ]
        # The title is the query, so no index gets it.
        hidden = [(p.model_copy(update={"title": "Paper"}), p.abstract) for p in papers]
        index_documents(container, hidden, progress)
    finally:
        container.close()

    order = random.Random(seed).sample(papers, len(papers))  # noqa: S311
    dev = {p.arxiv_id: " ".join(p.title.split()) for p in order[:dev_queries]}
    test = {p.arxiv_id: " ".join(p.title.split()) for p in order[dev_queries:][:test_queries]}
    qrels = {key: {key: 1} for key in (*dev, *test)}

    def search(name: str, queries: dict[str, str], weight: float) -> dict[str, Any]:
        settings = configure(
            base, directory, retrieval={"class_boost": weight, "class_aware": weight > 0}
        )
        other = Container(settings)
        try:
            drop_query_cache(other)
            return search_run(
                directory / "runs" / f"{name}-{weight}.jsonl",
                other.retriever().retrieve,
                # The words only. A colon in a title must not act as a filter.
                {key: text.replace(":", " ") for key, text in queries.items()},
                10,
                options=RetrievalOptions(),
                progress=progress,
            )
        finally:
            other.close()

    dev_runs = {weight: search("dev", dev, weight) for weight in WEIGHTS}
    dev_scores = {w: summarize(r, qrels) for w, r in dev_runs.items()}
    # Ties go to the smaller weight.
    best = max(WEIGHTS, key=lambda w: (dev_scores[w]["mrr@10"]["mean"], -w))
    off = search("test", test, 0.0)
    compared = {w: search("test", test, w) for w in sorted({best, 0.1} - {0.0})}
    results: dict[str, Any] = {
        "dev": {str(w): s for w, s in dev_scores.items()},
        "selected_weight": best,
        "test": {"0.0": summarize(off, qrels)},
    }
    for weight, found in compared.items():
        summary = summarize(found, qrels)
        for name in ("mrr@10", "ndcg@10"):
            summary[f"{name}_minus_off"] = paired_difference(
                per_query(found, qrels)[name], per_query(off, qrels)[name], seed
            )
        results["test"][str(weight)] = summary
    return save_result(
        output,
        "class_aware_arxiv",
        command=command,
        seed=seed,
        dataset={
            "name": "arXiv title-to-abstract known-item test",
            "documents": len(papers),
            "dev_queries": len(dev),
            "test_queries": len(test),
            "limits": [
                "Each query has one relevant paper, the paper that has this title.",
                "A title shares many words with its abstract, so the task is easy.",
                "Real research questions are not paper titles.",
                "The categories are the true arXiv categories of the papers.",
            ],
        },
        results=results,
    )
