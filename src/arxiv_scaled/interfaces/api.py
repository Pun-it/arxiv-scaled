"""HTTP API. Each route calls one service function. Heavy routes run in the thread pool."""

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any, Literal

import anyio
from fastapi import FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from arxiv_scaled.core.container import BoostMode, Container
from arxiv_scaled.core.errors import (
    ArxivScaledError,
    BudgetExceededError,
    ComponentUnavailableError,
    CreditBudgetError,
    LLMError,
    MissingDependencyError,
    NotFoundError,
    SourceError,
    StorageError,
)
from arxiv_scaled.core.models import (
    AgentEvent,
    DevCase,
    IngestRequest,
    RetrievalOptions,
    SearchFilter,
)
from arxiv_scaled.interfaces import service
from arxiv_scaled.interfaces.http_guard import Guard, error_body
from arxiv_scaled.interfaces.jobs import JobManager, QueueFullError
from arxiv_scaled.observability.logs import configure
from arxiv_scaled.observability.metrics import render
from arxiv_scaled.research.digest import build_digest, to_html, to_markdown
from arxiv_scaled.research.exports import export, select_papers
from arxiv_scaled.research.trends import trend_report

logger = logging.getLogger(__name__)

# First match wins, so a subclass comes before its base.
_STATUS: tuple[tuple[type[ArxivScaledError], int, str], ...] = (
    (NotFoundError, 404, "not_found"),
    (QueueFullError, 429, "queue_full"),
    (BudgetExceededError, 429, "budget_exceeded"),
    (CreditBudgetError, 429, "credits_exceeded"),
    (MissingDependencyError, 501, "missing_dependency"),
    (ComponentUnavailableError, 501, "unavailable"),
    (StorageError, 500, "storage"),
    (LLMError, 502, "model_failed"),
    (SourceError, 502, "source_failed"),
    (ArxivScaledError, 400, "bad_request"),
)
_MEDIA = {
    "bibtex": "application/x-bibtex",
    "ris": "application/x-research-info-systems",
    "csl": "application/vnd.citationstyles.csl+json",
}
_Id = Annotated[str, Query(min_length=1, max_length=64)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchBody(_Body):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    filter: SearchFilter = SearchFilter()
    options: RetrievalOptions = RetrievalOptions()
    pipeline: tuple[str, ...] = ()


class AskBody(_Body):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=100)
    filter: SearchFilter = SearchFilter()
    options: RetrievalOptions = RetrievalOptions()
    pipeline: tuple[str, ...] = ()
    boost: BoostMode = "default"


class CompareBody(_Body):
    ids: tuple[str, ...] = Field(min_length=1, max_length=6)
    boost: BoostMode = "default"


class ResearchBody(_Body):
    question: str = Field(min_length=1, max_length=4000)
    filter: SearchFilter = SearchFilter()
    pipeline: tuple[str, ...] = ()


class ComposeBody(_Body):
    cases: tuple[DevCase, ...] = Field(min_length=1, max_length=200)


class ProcedureBody(_Body):
    name: str = Field(min_length=1, max_length=100)
    applies_when: str = Field(min_length=1, max_length=500)
    steps: str = Field(min_length=1, max_length=2000)


class SyncBody(_Body):
    ids: tuple[str, ...] | None = Field(default=None, max_length=1000)
    force: bool = False


class MapBody(_Body):
    seeds: tuple[str, ...] = Field(min_length=1, max_length=20)
    backward: int = Field(default=1, ge=0, le=3)
    forward: int = Field(default=1, ge=0, le=3)
    max_nodes: int = Field(default=200, ge=1, le=1000)
    max_credits: int = Field(default=20, ge=0, le=100)
    format: Literal["json", "html"] = "json"


class MissingBody(_Body):
    limit: int = Field(default=10, ge=1, le=100)
    min_citers: int = Field(default=2, ge=1)


def _failure(error: ArxivScaledError) -> tuple[int, dict[str, dict[str, str]]]:
    status, code = next((s, c) for kind, s, c in _STATUS if isinstance(error, kind))
    return status, error_body(code, error.fault, error.action)


def _sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


async def _events(iterator: Iterator[AgentEvent]) -> AsyncGenerator[AgentEvent]:
    """Closes the agent stream when the reader stops, which cancels the work."""
    try:
        while (event := await run_in_threadpool(next, iterator, None)) is not None:
            yield event
    finally:
        with anyio.CancelScope(shield=True):
            close = getattr(iterator, "close", None)
            if close:
                await run_in_threadpool(close)


def create_app(container: Container | None = None) -> FastAPI:
    owned = container is None
    container = container or Container()
    settings = container.settings
    settings.check_api_exposure()
    # The server has a metrics route, so it needs a telemetry that records.
    if settings.observability.telemetry == "noop":
        settings.observability = settings.observability.model_copy(
            update={"telemetry": "prometheus"}
        )
    configure(settings)
    jobs = JobManager(container)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.close()
        if owned:
            container.close()

    app = FastAPI(
        title="arxiv-scaled",
        version="1.0.0",
        lifespan=lifespan,
        # The interactive pages load scripts from another host.
        docs_url=None,
        redoc_url=None,
    )
    if settings.api.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.api.cors_origins),
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["authorization", "content-type", "x-api-key", "x-request-id"],
        )
    app.add_middleware(Guard, settings=settings.api, telemetry=container.telemetry())

    @app.exception_handler(ArxivScaledError)
    async def expected(request: Request, error: ArxivScaledError) -> JSONResponse:
        status, body = _failure(error)
        if status >= 500:
            logger.error("Request failed: %s", error)
        return JSONResponse(body, status)

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def invalid(
        request: Request, error: RequestValidationError | ValidationError
    ) -> JSONResponse:
        faults = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()[:5]
        )
        body = error_body("invalid_request", f"The request is not valid ({faults}).", "Fix it.")
        return JSONResponse(body, 422)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        body = error_body("http_error", str(error.detail), "Check the method and the path.")
        return JSONResponse(body, error.status_code, headers=error.headers)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> Response:
        try:
            return JSONResponse({"status": "ready", **service.ready(container)})
        except ArxivScaledError as error:
            logger.error("Not ready: %s", error)
            return JSONResponse({"status": "not ready"}, 503)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(render(container), media_type="text/plain; version=0.0.4")

    # Questions

    @app.post("/search")
    def search(body: SearchBody) -> list[dict[str, Any]]:
        hits = service.search(
            container, body.query, body.top_k, body.filter, body.options, body.pipeline
        )
        return [hit.model_dump(mode="json") for hit in hits]

    def start(body: AskBody) -> Iterator[AgentEvent]:
        request = service.ask_request(
            container,
            body.question,
            body.session_id,
            body.top_k,
            body.filter,
            body.options,
        )
        return service.agent_for(container, body.pipeline, body.boost).agent().stream(request)

    @app.post("/ask")
    async def ask(body: AskBody, request: Request) -> Response:
        iterator = await run_in_threadpool(start, body)
        events = _events(iterator)
        try:
            async for event in events:
                if await request.is_disconnected():
                    return Response(status_code=499)
                if event.answer:
                    return JSONResponse(event.answer.model_dump(mode="json"))
        finally:
            await events.aclose()
        raise LLMError("The agent ended without an answer.", "Ask again.")

    @app.post("/ask/stream")
    async def ask_stream(body: AskBody) -> StreamingResponse:
        iterator = await run_in_threadpool(start, body)

        async def stream() -> AsyncIterator[str]:
            try:
                async for event in _events(iterator):
                    yield _sse(event.kind, event.model_dump_json())
            except ArxivScaledError as error:
                logger.error("Stream failed: %s", error)
                yield _sse("error", json.dumps(_failure(error)[1]))
            except Exception:
                logger.exception("Stream failed.")
                body = error_body("internal", "The server failed.", "Read the server log.")
                yield _sse("error", json.dumps(body))

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"cache-control": "no-store"}
        )

    @app.post("/compare")
    def compare(body: CompareBody) -> dict[str, Any]:
        return service.compare(container, body.ids, body.boost).model_dump(mode="json")

    @app.post("/research")
    def research(body: ResearchBody) -> dict[str, Any]:
        researcher = service.agent_for(container, body.pipeline).researcher()
        return researcher.research(body.question, body.filter).model_dump(mode="json")

    @app.get("/pipelines")
    def pipelines() -> dict[str, Any]:
        return {
            "retriever": settings.retrieval.retriever,
            "pipeline": settings.strategies.pipeline,
            "stages": container.registry.names("strategy"),
        }

    @app.post("/compose")
    def compose(body: ComposeBody) -> dict[str, Any]:
        return container.composer().compose(body.cases).model_dump(mode="json")

    # Papers. The IDs of old papers hold a slash, so the routes take a path.

    @app.get("/papers")
    def papers(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
        category: Annotated[list[str] | None, Query()] = None,
    ) -> dict[str, Any]:
        chosen = SearchFilter(categories=tuple(category or ()))
        state = container.state()
        found = state.list_papers(chosen, limit, offset)
        return {
            "total": state.count_papers(chosen),
            "papers": [r.model_dump(mode="json") for r in found],
        }

    @app.get("/papers/{reference:path}/similar")
    def similar(
        reference: str, top_k: Annotated[int, Query(ge=1, le=100)] = 8
    ) -> list[dict[str, Any]]:
        return [h.model_dump(mode="json") for h in service.similar(container, reference, top_k)]

    @app.get("/papers/{reference:path}/summary")
    def summary(reference: str) -> dict[str, Any]:
        return service.compare(container, [reference]).model_dump(mode="json")

    @app.get("/papers/{reference:path}")
    def paper(reference: str) -> dict[str, Any]:
        return service.get_paper(container, reference).model_dump(mode="json")

    # Ingestion

    @app.post("/ingest", status_code=202)
    def ingest(body: IngestRequest) -> dict[str, object]:
        return jobs.submit(body).view()

    @app.get("/ingest")
    def ingest_jobs() -> dict[str, Any]:
        return {
            "jobs": [j.view() for j in jobs.list()],
            "runs": [r.model_dump(mode="json") for r in container.state().list_runs()],
        }

    @app.get("/ingest/{job_id}")
    def ingest_job(job_id: str) -> dict[str, object]:
        return jobs.get(job_id).view()

    @app.delete("/ingest/{job_id}")
    def cancel_job(job_id: str) -> dict[str, object]:
        return jobs.cancel(job_id).view()

    @app.get("/dead-letters")
    def dead_letters() -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in container.state().list_failed()]

    @app.post("/dead-letters/retry", status_code=202)
    def retry() -> dict[str, object]:
        return jobs.submit(IngestRequest(retry_failed=True)).view()

    # Research features

    @app.get("/digests")
    def digests(
        topic: Annotated[str, Query(min_length=1, max_length=200)],
        days: Annotated[int | None, Query(ge=1, le=365)] = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
        format: Literal["json", "markdown", "html"] = "json",
    ) -> Response:
        result = build_digest(container, topic, days, limit)
        if format == "markdown":
            return PlainTextResponse(to_markdown(result), media_type="text/markdown")
        if format == "html":
            return HTMLResponse(to_html(result), headers={"content-security-policy": "sandbox"})
        data = asdict(result)
        for entry in data["entries"]:
            entry["paper"] = entry["paper"].model_dump(mode="json")
        data["since"], data["until"] = result.since.isoformat(), result.until.isoformat()
        return JSONResponse(data)

    @app.get("/trends")
    def trends(
        days: Annotated[int, Query(ge=2, le=3650)] = 28,
        bucket_days: Annotated[int, Query(ge=1, le=365)] = 7,
        top: Annotated[int, Query(ge=1, le=100)] = 10,
    ) -> dict[str, Any]:
        return asdict(trend_report(container, days, bucket_days, top))

    @app.get("/export")
    def export_papers(
        format: Literal["bibtex", "ris", "csl"] = "bibtex",
        id: Annotated[list[str] | None, Query(max_length=200)] = None,
        q: Annotated[str, Query(max_length=500)] = "",
        limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    ) -> Response:
        text = export(select_papers(container, id or (), q, limit), format)
        return Response(text, media_type=_MEDIA[format])

    # Threads

    @app.get("/threads")
    def threads() -> list[str]:
        return container.memory().sessions()

    @app.get("/threads/{name}")
    def thread(name: str, limit: Annotated[int, Query(ge=1, le=200)] = 50) -> list[dict[str, Any]]:
        return [t.model_dump(mode="json") for t in container.memory().history(name, limit)]

    @app.delete("/threads/{name}")
    def delete_thread(name: str) -> dict[str, int]:
        count = container.memory().clear(name)
        if not count:
            raise NotFoundError(f"There is no thread '{name}'.", "List them with GET /threads.")
        return {"deleted": count}

    # Small model

    @app.post("/model/probe")
    def probe(refresh: bool = False) -> dict[str, Any]:
        profile = container.reasoner().probe(refresh)
        return {**profile.model_dump(mode="json"), "strong": profile.strong}

    @app.get("/model/escalations")
    def escalations() -> dict[str, Any]:
        return container.reasoner().escalations().model_dump(mode="json")

    @app.get("/procedures")
    def procedures() -> list[dict[str, Any]]:
        return [p.model_dump(mode="json") for p in container.reasoner().procedures()]

    @app.post("/procedures", status_code=201)
    def add_procedure(body: ProcedureBody) -> dict[str, Any]:
        added = container.reasoner().add_procedure(body.name, body.applies_when, body.steps)
        return added.model_dump(mode="json")

    @app.post("/procedures/{procedure_id}/approve")
    def approve(procedure_id: str) -> dict[str, str]:
        if not container.reasoner().approve_procedure(procedure_id):
            raise NotFoundError("No learned procedure has this ID.", "List them: GET /procedures.")
        return {"approved": procedure_id}

    @app.delete("/procedures/{procedure_id}")
    def delete_procedure(procedure_id: str) -> dict[str, str]:
        if not container.reasoner().remove_procedure(procedure_id):
            raise NotFoundError("No procedure has this ID.", "List them: GET /procedures.")
        return {"deleted": procedure_id}

    # Citations

    @app.post("/citations/sync")
    def sync(body: SyncBody) -> dict[str, Any]:
        return container.citations().sync(body.ids, body.force).model_dump(mode="json")

    @app.get("/citations/counts")
    def counts(id: Annotated[list[str], Query(max_length=200)]) -> dict[str, Any]:
        found = container.citations().impacts([service.arxiv_id(i) for i in id])
        return {key: value.model_dump(mode="json") for key, value in found.items()}

    @app.get("/citations/neighbors")
    def neighbors(id: _Id) -> dict[str, Any]:
        found = service.references(container, id)
        return {key: [n.model_dump(mode="json") for n in nodes] for key, nodes in found.items()}

    @app.get("/citations/matrix")
    def matrix() -> list[dict[str, Any]]:
        return [f.model_dump(mode="json") for f in container.citations().category_flows()]

    @app.get("/citations/related")
    def related(id: _Id, top_k: Annotated[int, Query(ge=1, le=100)] = 10) -> list[dict[str, Any]]:
        found = container.citations().related(service.arxiv_id(id), top_k)
        return [r.model_dump(mode="json") for r in found]

    @app.get("/citations/missing")
    def missing(
        min_citers: Annotated[int, Query(ge=1)] = 2,
        top_k: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> list[dict[str, Any]]:
        found = container.citations().missing_papers(min_citers, top_k)
        return [m.model_dump(mode="json") for m in found]

    @app.post("/citations/missing/ingest")
    def ingest_missing(body: MissingBody) -> dict[str, Any]:
        report = container.citations().ingest_missing(body.limit, body.min_citers)
        return report.model_dump(mode="json")

    # POST, because the first call for a paper downloads its PDF.
    @app.post("/citations/why")
    def why(citing: _Id, cited: _Id) -> list[dict[str, Any]]:
        found = container.citations().why_cites(citing, cited)
        return [c.model_dump(mode="json") for c in found]

    @app.get("/citations/said")
    def said(cited: _Id) -> list[dict[str, Any]]:
        return [c.model_dump(mode="json") for c in container.citations().said_about(cited)]

    @app.post("/citations/map")
    def citation_map(body: MapBody) -> Response:
        built = service.build_map(
            container, body.seeds, body.backward, body.forward, body.max_nodes, body.max_credits
        )
        if body.format == "html":
            page = service.map_html(container, built)
            return HTMLResponse(page, headers={"content-security-policy": "sandbox allow-scripts"})
        return JSONResponse(built.model_dump(mode="json"))

    return app
