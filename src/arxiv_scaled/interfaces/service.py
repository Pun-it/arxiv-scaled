"""One entry for the CLI, the API, the UI, and the MCP server. It only calls the ports."""

import tempfile
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path

from arxiv_scaled.core.container import BoostMode, Container
from arxiv_scaled.core.errors import ConfigError, NotFoundError
from arxiv_scaled.core.models import (
    AskRequest,
    CitationMap,
    Classification,
    MapNode,
    Paper,
    PaperRecord,
    PaperStatus,
    PaperTable,
    RetrievalOptions,
    RetrievalRequest,
    SearchFilter,
    SearchHit,
    parse_arxiv_id,
)
from arxiv_scaled.core.ports import TrainableClassifier

MAX_PIPELINE = 11


def stages(pipeline: str | Sequence[str] | None) -> tuple[str, ...]:
    items = pipeline.split(",") if isinstance(pipeline, str) else list(pipeline or ())
    names = tuple(name.strip() for name in items if name.strip())
    if len(names) > MAX_PIPELINE or len(set(names)) != len(names):
        raise ConfigError(
            "A pipeline names each stage one time.", "Remove the repeated stage names."
        )
    return names


def arxiv_id(reference: str) -> str:
    try:
        return parse_arxiv_id(reference)[0]
    except ValueError as error:
        raise ConfigError(str(error), "Correct the ID.") from None


def day(value: date | str | None, end: bool = False) -> datetime | None:
    if value is None or value == "":
        return None
    try:
        parsed = date.fromisoformat(value) if isinstance(value, str) else value
    except ValueError:
        raise ConfigError(
            f"'{value}' is not a date.", "Use the form YYYY-MM-DD, such as 2026-01-31."
        ) from None
    return datetime.combine(parsed, time.max if end else time.min, UTC)


def search(
    container: Container,
    query: str,
    top_k: int | None = None,
    filter: SearchFilter = SearchFilter(),
    options: RetrievalOptions = RetrievalOptions(),
    pipeline: str | Sequence[str] | None = None,
) -> list[SearchHit]:
    if not query.strip():
        raise ConfigError("The query is empty.", "Write one or more search words.")
    target = container.variant(stages(pipeline))
    request = RetrievalRequest(
        query=query,
        top_k=top_k or container.settings.retrieval.top_k,
        filter=filter,
        options=options,
    )
    return target.retriever().retrieve(request)


def similar(container: Container, reference: str, top_k: int = 8) -> list[SearchHit]:
    return container.retriever().similar(arxiv_id(reference), top_k)


# Filter tokens leave the question, so that the model does not read them.
def ask_request(
    container: Container,
    question: str,
    session_id: str | None = None,
    top_k: int | None = None,
    filter: SearchFilter = SearchFilter(),
    options: RetrievalOptions = RetrievalOptions(),
) -> AskRequest:
    parse = container.registry.create("query_parser", "default", container)
    words, filter = parse(question, filter)
    if not words.strip():
        raise ConfigError("The question is empty.", "Write a question.")
    return AskRequest(
        question=words, session_id=session_id, top_k=top_k, filter=filter, options=options
    )


def agent_for(
    container: Container, pipeline: str | Sequence[str] | None = None, boost: BoostMode = "default"
) -> Container:
    return container.variant(stages(pipeline), boost)


def get_paper(container: Container, reference: str) -> PaperRecord:
    key = arxiv_id(reference)
    record = container.state().get(key)
    if record is None:
        raise NotFoundError(f"The paper {key} is not in the library.", "Ingest it first.")
    return record


def compare(
    container: Container, references: Sequence[str], boost: BoostMode = "default"
) -> PaperTable:
    ids = [arxiv_id(r) for r in references]
    return container.variant(boost=boost).analyst().compare(ids)


def classify(
    container: Container, reference: str = "", title: str = "", abstract: str = ""
) -> tuple[Classification, ...]:
    if reference:
        paper = get_paper(container, reference).paper
    elif title:
        now = container.clock().now()
        paper = Paper(
            arxiv_id="0000.00000",
            title=title,
            abstract=abstract,
            authors=(),
            categories=("cs.LG",),
            primary_category="cs.LG",
            published=now,
            updated=now,
            abs_url="",
            pdf_url="",
        )
    else:
        raise ConfigError("There is nothing to classify.", "Give an arXiv ID, or give a title.")
    return container.classifier().classify([paper])[0]


def train_classifier(container: Container, name: str = "linear") -> dict[str, float]:
    classifier = container.registry.create("classifier", name, container)
    if not isinstance(classifier, TrainableClassifier):
        raise ConfigError(f"The classifier '{name}' cannot be trained.", "Use linear or tfidf.")
    records = container.state().list_papers(limit=None)
    return classifier.train([r.paper for r in records if r.status is PaperStatus.INDEXED])


def references(container: Container, reference: str) -> dict[str, list[MapNode]]:
    cited, citing = container.citations().neighbors(arxiv_id(reference))
    return {"references": cited, "cited_by": citing}


def build_map(
    container: Container,
    seeds: Sequence[str],
    backward: int = 1,
    forward: int = 1,
    max_nodes: int = 200,
    max_credits: int = 20,
) -> CitationMap:
    return container.citations().build_map(
        [arxiv_id(s) for s in seeds], backward, forward, max_nodes, max_credits
    )


def map_html(container: Container, citation_map: CitationMap) -> str:
    with tempfile.TemporaryDirectory() as directory:
        paths = container.citations().export_map(citation_map, Path(directory))
        return next(p for p in paths if p.suffix == ".html").read_text(encoding="utf-8")


def explain(hit: SearchHit) -> str:
    parts = [f"{name} {value:.3f}" for name, value in hit.scores if value is not None]
    if hit.trace:
        parts.append("stages " + " > ".join(f"{name} {score:.3f}" for name, score in hit.trace))
    if hit.impact and hit.impact.citation_count is not None:
        parts.append(f"citations {hit.impact.citation_count} (as of {hit.impact.as_of})")
    return ", ".join(parts)


def ready(container: Container) -> dict[str, int]:
    with container.database().read() as connection:
        connection.execute("SELECT 1")
    return {"chunks": container.vector_store().count()}
