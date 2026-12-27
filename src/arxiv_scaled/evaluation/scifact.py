"""Retrieval benchmark on BEIR SciFact. The data is downloaded at run time."""

import csv
import io
import json
import random
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import SourceError
from arxiv_scaled.core.models import DevCase, Paper, RetrievalOptions
from arxiv_scaled.core.security import check_url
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

_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
_MAX_BYTES = 20_000_000
LICENSE = "SciFact data: CC BY-NC 4.0 (allenai/scifact). Downloaded at run time, not redistributed."
# BEIR paper, table 2: BM25 (Anserini, title and text) nDCG@10 on SciFact.
PUBLISHED_BM25_NDCG10 = 0.665


@dataclass
class Dataset:
    # Document ID to (title, text)
    documents: dict[str, tuple[str, str]]
    queries: dict[str, str]
    test: dict[str, dict[str, int]]
    train: dict[str, dict[str, int]]


def _download(path: Path) -> None:
    check_url(_URL, ("public.ukp.informatik.tu-darmstadt.de",))
    data = bytearray()
    try:
        with httpx.stream("GET", _URL, timeout=60, headers={"User-Agent": "arxiv-scaled/1.0"}) as r:
            r.raise_for_status()
            for piece in r.iter_bytes():
                data += piece
                if len(data) > _MAX_BYTES:
                    raise SourceError("The SciFact download is too large.", "Check the source URL.")
    except httpx.HTTPError as error:
        raise SourceError(
            f"The SciFact download failed ({type(error).__name__}).",
            "Check the network and run again.",
        ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(data))


def load(work: Path) -> Dataset:
    path = work / "scifact.zip"
    if not path.exists():
        _download(path)
    with zipfile.ZipFile(path) as archive:
        # Members are read by name. Nothing is extracted to disk.
        def text(name: str) -> str:
            return archive.read(f"scifact/{name}").decode("utf-8")

        def rows(name: str) -> list[dict[str, Any]]:
            return [json.loads(line) for line in text(name).split("\n") if line.strip()]

        def qrels(name: str) -> dict[str, dict[str, int]]:
            found: dict[str, dict[str, int]] = {}
            for row in csv.DictReader(io.StringIO(text(name)), delimiter="\t"):
                found.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
            return found

        return Dataset(
            {r["_id"]: (r["title"], r["text"]) for r in rows("corpus.jsonl")},
            {r["_id"]: r["text"] for r in rows("queries.jsonl")},
            qrels("qrels/test.tsv"),
            qrels("qrels/train.tsv"),
        )


def paper_of(number: int, title: str, text: str) -> Paper:
    when = datetime(2000, 1, 1, tzinfo=UTC)
    arxiv_id = f"{1 + number // 90000:04d}.{number % 90000:05d}"
    return Paper(
        arxiv_id=arxiv_id,
        title=title or "Untitled",
        abstract=text,
        authors=(),
        categories=("q-bio.OT",),
        primary_category="q-bio.OT",
        published=when,
        updated=when,
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


def run(
    base: Settings,
    work: Path,
    output: Path,
    command: str,
    seed: int = 0,
    dev_cases: int = 60,
    budget: int = 8,
    progress: Progress = print,
) -> Path:
    data = load(work)
    papers = {
        key: paper_of(number, *data.documents[key])
        for number, key in enumerate(sorted(data.documents), start=1)
    }
    back = {paper.arxiv_id: key for key, paper in papers.items()}
    # SciFact has no arXiv categories and no labels, so both class features are off.
    settings = configure(
        base,
        work / "scifact",
        classify={"min_score": 0.0},
        retrieval={"class_aware": False, "mmr": False, "top_k": 10},
        strategies={
            "composer_budget": budget,
            "composer_stages": ("hybrid", "graph", "contextual", "tree", "late", "corrective"),
        },
    )
    queries = {key: data.queries[key] for key in data.test}
    runs: dict[str, Any] = {}
    container = Container(settings)
    try:
        index_documents(container, [(p, p.abstract) for p in papers.values()], progress)

        def one(name: str, options: RetrievalOptions, pipeline: tuple[str, ...] = ()) -> None:
            drop_query_cache(container)
            target = container.variant(pipeline) if pipeline else container
            runs[name] = search_run(
                work / "scifact" / "runs" / f"{name}.jsonl",
                target.retriever().retrieve,
                queries,
                10,
                back.__getitem__,
                options,
                progress,
            )

        one("bm25", RetrievalOptions(dense=False))
        one("dense", RetrievalOptions(lexical=False))
        one("hybrid", RetrievalOptions())
        one("hybrid_mmr", RetrievalOptions(mmr=True))
        one("hybrid_rerank", RetrievalOptions(rerank=True))
        one("hybrid_late", RetrievalOptions(), ("hybrid", "late"))
        one("graph", RetrievalOptions(), ("graph",))
        one("contextual", RetrievalOptions(), ("contextual",))

        # BEIR gives title and text the same weight. This run checks the harness.
        flat = Container(
            configure(
                settings,
                settings.data_dir,
                retrieval={"title_weight": 1.0, "abstract_weight": 1.0, "body_weight": 1.0},
            )
        )
        try:
            runs["bm25_equal_weights"] = search_run(
                work / "scifact" / "runs" / "bm25_equal_weights.jsonl",
                flat.retriever().retrieve,
                queries,
                10,
                back.__getitem__,
                RetrievalOptions(dense=False),
                progress,
            )
        finally:
            flat.close()

        composed: dict[str, Any] | None = None
        # --dev-cases 0 skips the composer.
        if dev_cases:
            chosen = random.Random(seed).sample(sorted(data.train), min(dev_cases, len(data.train)))  # noqa: S311
            composed_path = work / "scifact" / "composed.json"
            if composed_path.exists():
                composed = json.loads(composed_path.read_text(encoding="utf-8"))
            else:
                cases = [
                    DevCase(
                        question=data.queries[key],
                        relevant=tuple(papers[doc].arxiv_id for doc in data.train[key]),
                        split="dev",
                    )
                    for key in chosen
                ]
                progress(f"composer: {len(cases)} train queries, budget {budget}")
                report = container.composer().compose(cases)
                composed = {
                    "best": list(report.best.stages),
                    "dev_cases": report.cases,
                    "tried": [
                        {"stages": list(t.stages), "dev_ndcg@10": t.score, "error": t.error}
                        for t in report.tried
                    ],
                }
                composed_path.write_text(json.dumps(composed), encoding="utf-8")
            one("composed", RetrievalOptions(), tuple(composed["best"]))
    finally:
        container.close()

    hybrid = per_query(runs["hybrid"], data.test)["ndcg@10"]
    results: dict[str, Any] = {}
    for name, found in runs.items():
        results[name] = summarize(found, data.test)
        results[name]["ndcg@10_minus_hybrid"] = paired_difference(
            per_query(found, data.test)["ndcg@10"], hybrid, seed
        )
    if composed:
        results["composer"] = composed
    results["published_bm25_ndcg@10"] = PUBLISHED_BM25_NDCG10
    return save_result(
        output,
        "retrieval_scifact",
        command=command,
        seed=seed,
        dataset={
            "name": "BEIR SciFact",
            "license": LICENSE,
            "documents": len(data.documents),
            "test_queries": len(data.test),
            "embedding_model": settings.embed.model,
            "onnx_providers": list(settings.embed.providers) or ["CPUExecutionProvider"],
        },
        results=results,
    )
