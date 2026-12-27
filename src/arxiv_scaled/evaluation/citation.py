"""Citation benchmarks on real papers with OpenAlex data."""

import random
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import NotFoundError
from arxiv_scaled.core.models import (
    IngestRequest,
    Paper,
    ReferenceBenchmark,
    RetrievalOptions,
    SourceQuery,
)
from arxiv_scaled.core.settings import Settings
from arxiv_scaled.evaluation.metrics import bootstrap_ci, paired_difference
from arxiv_scaled.evaluation.report import save_result
from arxiv_scaled.evaluation.runner import (
    Progress,
    configure,
    drop_query_cache,
    per_query,
    search_run,
    summarize,
)

_TOPIC = "question answering"
_CATEGORIES = ("cs.CL",)
# The library ends before the first query paper, so no link comes from a query.
_LIBRARY_YEARS = (2019, 2020, 2021, 2022)
_QUERY_WINDOW = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2024, 6, 30, tzinfo=UTC))
_SPLIT = date(2021, 1, 1)
BOOSTS = (0.0, 0.1, 0.25, 0.5, 1.0)


def _interval(values: Sequence[float]) -> dict[str, float]:
    low, high = bootstrap_ci(values)
    mean = float(np.mean(values)) if values else 0.0
    return {"mean": mean, "ci_low": low, "ci_high": high}


def held_out(found: ReferenceBenchmark, after: date | None = None) -> dict[str, Any]:
    keep = [
        n
        for n, day in enumerate(found.case_dates)
        if after is None or (day is not None and day >= after)
    ]
    scores = {s.method: s for s in found.scores}
    combined = [scores["combined"].recalls[n] for n in keep]
    result: dict[str, Any] = {"cases": len(keep)}
    for name, method in scores.items():
        recalls = [method.recalls[n] for n in keep]
        result[name] = {
            f"recall@{found.k}": _interval(recalls),
            "mrr": _interval([method.reciprocal_ranks[n] for n in keep]),
            "combined_minus_this_recall": paired_difference(combined, recalls),
        }
    return result


def _ingest(container: Container, per_half: int, progress: Progress) -> None:
    state = container.state()
    for year in _LIBRARY_YEARS:
        for first, last in ((1, 6), (7, 12)):
            key = f"eval:{year}-{first}"
            if state.get_watermark(key):
                continue
            report = container.pipeline().run(
                IngestRequest(
                    categories=_CATEGORIES,
                    text=_TOPIC,
                    since=datetime(year, first, 1, tzinfo=UTC),
                    until=datetime(year, last, 30 if last == 6 else 31, tzinfo=UTC),
                    max_papers=per_half,
                    full_text=False,
                )
            )
            state.set_watermark(key, container.clock().now())
            progress(f"library {year} month {first}: {report.indexed} papers")


def _query_papers(container: Container, path: Path, count: int) -> list[Paper]:
    if path.exists():
        lines = path.read_text(encoding="utf-8").split("\n")
        return [Paper.model_validate_json(line) for line in lines if line]
    query = SourceQuery(
        categories=_CATEGORIES,
        text=_TOPIC,
        since=_QUERY_WINDOW[0],
        until=_QUERY_WINDOW[1],
        max_results=count,
    )
    papers = list(container.source().search(query))
    path.write_text("".join(p.model_dump_json() + "\n" for p in papers), encoding="utf-8")
    return papers


def run(
    base: Settings,
    work: Path,
    output: Path,
    command: str,
    seed: int = 0,
    per_half: int = 40,
    query_papers: int = 300,
    credits: int = 300,
    progress: Progress = print,
) -> Path:
    directory = work / "citation"
    directory.mkdir(parents=True, exist_ok=True)
    settings = configure(
        base,
        directory,
        citations={"daily_credits": credits},
        ingest={"full_text": False, "source": "arxiv"},
        retrieval={"citation_boost": 0.0, "mmr": False},
    )
    container = Container(settings)
    try:
        _ingest(container, per_half, progress)
        sync = container.citations().sync()
        progress(
            f"citation sync: {sync.found}/{sync.requested} found, {sync.stopped or 'complete'}"
        )
        found = container.citations().benchmark(k=20, seed=seed)

        library = [r.paper.arxiv_id for r in container.state().list_papers(limit=None)]
        queries = _query_papers(container, directory / "queries.jsonl", query_papers)
        source = container.citation_source()
        node = {
            work_.openalex_id: work_.arxiv_id
            for _, works in source.by_arxiv(library)
            for work_ in works
            if work_.arxiv_id
        }
        cites: dict[str, dict[str, int]] = {}
        for _, works in source.by_arxiv([p.arxiv_id for p in queries]):
            for item in works:
                hits = {node[r]: 1 for r in item.referenced_works if r in node}
                if item.arxiv_id and len(hits) >= 2:
                    cites[item.arxiv_id] = hits
        used = source.credits_used_today()
        progress(f"{len(cites)} query papers cite 2 or more library papers; {used} credits")
    finally:
        container.close()

    usable = [p for p in queries if p.arxiv_id in cites]
    if len(usable) < 20:
        raise NotFoundError(
            f"Only {len(usable)} query papers have references in the library.",
            "Raise --per-half or --query-papers and run again.",
        )
    order = random.Random(seed).sample(usable, len(usable))  # noqa: S311
    text = {p.arxiv_id: " ".join(p.title.split()).replace(":", " ") for p in order}
    half = len(order) // 2
    dev = {p.arxiv_id: text[p.arxiv_id] for p in order[:half]}
    test = {p.arxiv_id: text[p.arxiv_id] for p in order[half:]}

    def search(name: str, part: dict[str, str], boost: float, stages: tuple[str, ...] = ()) -> Any:
        other = Container(configure(settings, directory, retrieval={"citation_boost": boost}))
        try:
            drop_query_cache(other)
            target = other.variant(stages) if stages else other
            return search_run(
                directory / "runs" / f"{name}.jsonl",
                target.retriever().retrieve,
                part,
                20,
                options=RetrievalOptions(),
                progress=progress,
            )
        finally:
            other.close()

    dev_scores = {str(b): summarize(search(f"dev-boost-{b}", dev, b), cites, 20) for b in BOOSTS}
    best = max(BOOSTS, key=lambda b: (dev_scores[str(b)]["ndcg@20"]["mean"], -b))
    plain = search("test-hybrid", test, 0.0)
    others = {
        "hybrid_citation_stage": search("test-stage", test, 0.0, ("hybrid", "citation")),
        "boost_0.25": search("test-boost-0.25", test, 0.25),
    }
    if best:
        others[f"boost_{best}"] = search(f"test-boost-{best}", test, best)
    task: dict[str, Any] = {
        "dev": dev_scores,
        "selected_boost": best,
        "test": {"hybrid": summarize(plain, cites, 20)},
    }
    for name, result in others.items():
        summary = summarize(result, cites, 20)
        for measure in ("ndcg@20", "recall@20"):
            summary[f"{measure}_minus_hybrid"] = paired_difference(
                per_query(result, cites, 20)[measure], per_query(plain, cites, 20)[measure], seed
            )
        task["test"][name] = summary

    return save_result(
        output,
        "citation_openalex",
        command=command,
        seed=seed,
        dataset={
            "name": f"arXiv {_CATEGORIES[0]} papers about '{_TOPIC}', OpenAlex references",
            "library_papers": len(library),
            "library_years": list(_LIBRARY_YEARS),
            "library_found_in_openalex": sync.found,
            "query_papers": len(queries),
            "usable_query_papers": len(usable),
            "openalex_credits_today": used,
            "limits": [
                "One topic and one category.",
                "Many preprints have no reference list in OpenAlex.",
                "Citation counts include the citations of the query papers.",
            ],
        },
        results={
            "held_out_references": {"all": held_out(found), "since_2021": held_out(found, _SPLIT)},
            "cite_recommendation": task,
        },
    )
