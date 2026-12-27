"""Shared steps of the retrieval benchmarks: index, search with resume, score."""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import (
    Chunk,
    Paper,
    PaperRecord,
    PaperStatus,
    RetrievalOptions,
    RetrievalRequest,
    SearchHit,
)
from arxiv_scaled.core.settings import Settings
from arxiv_scaled.evaluation.metrics import (
    bootstrap_ci,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

Progress = Callable[[str], None]
Qrels = Mapping[str, Mapping[str, int]]
_BATCH = 256


def configure(base: Settings, work: Path, **sections: Mapping[str, Any]) -> Settings:
    updates: dict[str, Any] = {"data_dir": work}
    for name, values in sections.items():
        updates[name] = getattr(base, name).model_copy(update=dict(values))
    return base.model_copy(update=updates)


# A document is indexed as one abstract chunk. Papers that are indexed already are skipped.
def index_documents(
    container: Container, documents: Sequence[tuple[Paper, str]], progress: Progress
) -> None:
    state = container.state()
    todo = [(p, t) for p, t in documents if state.get(p.arxiv_id) is None]
    labelled = bool(todo) and container.settings.classify.min_score > 0
    for start in range(0, len(todo), _BATCH):
        batch = todo[start : start + _BATCH]
        found = container.classifier().classify([p for p, _ in batch]) if labelled else None
        # Fills the embedding cache in batches. The indexer then reads it.
        container.embedder().embed_documents([f"{p.title}\n{t}" for p, t in batch])
        with container.database().transaction():
            for number, (paper, text) in enumerate(batch):
                labels = found[number] if found else ()
                chunk = Chunk.build(
                    paper, 0, text, section="Abstract", labels=tuple(c.label for c in labels)
                )
                container.indexer().index(paper, [chunk])
                state.save(
                    PaperRecord(
                        paper=paper,
                        status=PaperStatus.INDEXED,
                        classifications=labels,
                        chunk_count=1,
                        indexed_at=container.clock().now(),
                    )
                )
        progress(f"indexed {min(start + _BATCH, len(todo))}/{len(todo)}")


def drop_query_cache(container: Container) -> None:
    # Else a later configuration gets the query vectors for free and looks faster.
    with container.database().transaction() as connection:
        found = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'embedding_cache'"
        ).fetchone()
        if found:
            connection.execute("DELETE FROM embedding_cache WHERE model LIKE '%#query'")


def search_run(
    path: Path,
    search: Callable[[RetrievalRequest], list[SearchHit]],
    queries: Mapping[str, str],
    top_k: int,
    ids: Callable[[str], str] = str,
    options: RetrievalOptions = RetrievalOptions(),
    progress: Progress = print,
) -> dict[str, Any]:
    """Returns the ranking and the time of each query. A stopped run continues."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, Any] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["query"]] = row
    todo = [key for key in queries if key not in done]
    if todo:
        # The first call builds indexes and loads models. Its time is not a query time.
        started = time.perf_counter()
        search(RetrievalRequest(query=queries[todo[0]], top_k=top_k, options=options))
        progress(f"{path.stem}: first call {time.perf_counter() - started:.1f} s")
    with path.open("a", encoding="utf-8") as handle:
        for number, key in enumerate(todo, start=1):
            # The warm-up cached the vector of the first query, so its time is left out.
            request = RetrievalRequest(query=queries[key], top_k=top_k, options=options)
            started = time.perf_counter()
            hits = search(request)
            seconds = None if number == 1 else time.perf_counter() - started
            row = {
                "query": key,
                "ranked": [ids(h.chunk.arxiv_id) for h in hits],
                "seconds": seconds,
            }
            done[key] = row
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if number % 50 == 0 or number == len(todo):
                progress(f"{path.stem}: {number}/{len(todo)} queries")
    return {key: done[key] for key in queries}


def per_query(run: Mapping[str, Any], qrels: Qrels, k: int = 10) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {f"ndcg@{k}": [], f"recall@{k}": [], f"mrr@{k}": []}
    for key, row in run.items():
        for name, measure in zip(values, (ndcg_at_k, recall_at_k, reciprocal_rank), strict=True):
            values[name].append(measure(row["ranked"], qrels[key], k))
    return values


def summarize(run: Mapping[str, Any], qrels: Qrels, k: int = 10) -> dict[str, Any]:
    summary: dict[str, Any] = {"queries": len(run)}
    for name, values in per_query(run, qrels, k).items():
        low, high = bootstrap_ci(values)
        summary[name] = {"mean": float(np.mean(values)), "ci_low": low, "ci_high": high}
    seconds = [row["seconds"] for row in run.values() if row["seconds"] is not None]
    if seconds:
        p50, p95 = np.percentile(seconds, [50, 95])
        summary["latency_ms"] = {"p50": float(p50) * 1000, "p95": float(p95) * 1000}
    return summary
