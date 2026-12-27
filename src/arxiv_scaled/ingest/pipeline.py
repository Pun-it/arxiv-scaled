import logging
import uuid
from datetime import datetime, timedelta
from threading import Event
from typing import TYPE_CHECKING

from arxiv_scaled.core.errors import ArxivScaledError, ConfigError, SourceError, StorageError
from arxiv_scaled.core.models import (
    IngestError,
    IngestReport,
    IngestRequest,
    IngestStage,
    Paper,
    PaperRecord,
    PaperStatus,
    ParsedDocument,
    Section,
    SourceQuery,
)
from arxiv_scaled.ingest.lock import exclusive_lock

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

logger = logging.getLogger(__name__)

# The largest query that SourceQuery accepts.
_MAX_RESULTS = 10_000


def abstract_document(paper: Paper) -> ParsedDocument:
    return ParsedDocument(
        arxiv_id=paper.arxiv_id,
        version=paper.version,
        # The indexes get the title from the metadata, so the text does not repeat it.
        sections=(Section(title="Abstract", text=paper.abstract or paper.title),),
        page_count=0,
    )


class _Run:
    def __init__(self) -> None:
        self.fetched = self.indexed = self.updated = self.skipped = self.failed = self.chunks = 0
        self.errors: list[IngestError] = []
        self.stored: list[str] = []
        self.truncated = False
        self.newest: datetime | None = None

    def error(self, stage: IngestStage, message: str, arxiv_id: str | None = None) -> None:
        self.errors.append(IngestError(stage=stage, message=message, arxiv_id=arxiv_id))


class DefaultPipeline:
    def __init__(self, container: "Container") -> None:
        self.container = container

    def run(
        self, request: IngestRequest = IngestRequest(), stop: Event | None = None
    ) -> IngestReport:
        clock = self.container.clock()
        run = _Run()
        with exclusive_lock(self.container.settings.data_dir / "ingest.lock"):
            started = clock.now()
            query, limit = self._query(request, started)
            if query is not None:
                self._consume(query, limit, request, run, stop)
            if self.container.settings.ingest.enrich and run.stored:
                self._enrich(run)
        report = IngestReport(
            run_id=uuid.uuid4().hex,
            started_at=started,
            finished_at=clock.now(),
            fetched=run.fetched,
            indexed=run.indexed,
            updated=run.updated,
            skipped=run.skipped,
            failed=run.failed,
            chunks=run.chunks,
            errors=tuple(run.errors),
            truncated=run.truncated,
            newest_published=run.newest,
        )
        self.container.state().save_run(report)
        telemetry = self.container.telemetry()
        for outcome in ("indexed", "updated", "skipped", "failed"):
            telemetry.count("ingest_papers_total", getattr(report, outcome), outcome=outcome)
        telemetry.observe(
            "ingest_run_seconds", (report.finished_at - report.started_at).total_seconds()
        )
        return report

    # Citation data is extra. A failure keeps the papers indexed.
    def _enrich(self, run: _Run) -> None:
        try:
            stopped = self.container.citations().sync(run.stored).stopped
        except SourceError as error:
            stopped = str(error)
        if stopped:
            run.error(IngestStage.ENRICH, stopped)

    # Returns the query and the largest number of papers to process.
    def _query(self, request: IngestRequest, now: datetime) -> tuple[SourceQuery | None, int]:
        settings = self.container.settings.ingest
        if request.retry_failed:
            ids = tuple(r.paper.arxiv_id for r in self.container.state().list_failed())
            ids = ids[: request.max_papers or _MAX_RESULTS]
            return (SourceQuery(ids=ids, max_results=len(ids)) if ids else None), len(ids)
        if request.arxiv_ids:
            count = min(len(request.arxiv_ids), _MAX_RESULTS)
            return SourceQuery(ids=request.arxiv_ids, max_results=count), count
        # A local folder has no daily window and no arXiv categories.
        local = settings.source == "local"
        since = request.since
        # A search for words or authors looks at all dates.
        if since is None and not (local or request.text or request.authors):
            since = (request.until or now) - timedelta(days=settings.lookback_days)
        query = SourceQuery(
            categories=request.categories or (() if local else settings.categories),
            text=request.text,
            authors=request.authors,
            since=since,
            until=request.until,
            max_results=_MAX_RESULTS,
        )
        return query, request.max_papers or settings.max_papers

    def _consume(
        self,
        query: SourceQuery,
        limit: int,
        request: IngestRequest,
        run: _Run,
        stop: Event | None,
    ) -> None:
        state = self.container.state()
        processed = 0
        try:
            for paper in self.container.source().search(query):
                if stop is not None and stop.is_set():
                    run.truncated = True
                    return
                previous = state.get(paper.arxiv_id)
                skip = self._skip(paper, previous, request)
                # Skipped papers cost nothing, so they do not use the limit.
                if not skip and processed >= limit:
                    run.truncated = True
                    return
                run.fetched += 1
                if skip:
                    run.skipped += 1
                else:
                    processed += 1
                    self._process(paper, previous, request, run)
                run.newest = max(run.newest or paper.published, paper.published)
            run.truncated = run.fetched >= _MAX_RESULTS
        except SourceError as error:
            logger.error("The source failed: %s", error)
            run.error(IngestStage.FETCH, str(error))
            run.truncated = True

    def _skip(self, paper: Paper, previous: PaperRecord | None, request: IngestRequest) -> bool:
        if previous is None or paper.version > previous.paper.version:
            return False
        if paper.version < previous.paper.version:
            # An old version never replaces a newer one.
            return True
        if request.force or request.retry_failed:
            return False
        if previous.status is PaperStatus.INDEXED:
            return True
        return previous.attempts >= self.container.settings.ingest.max_attempts

    def _process(
        self, paper: Paper, previous: PaperRecord | None, request: IngestRequest, run: _Run
    ) -> None:
        container = self.container
        stage = IngestStage.CLASSIFY
        try:
            classifications = container.classifier().classify([paper])[0]
            full_text = request.full_text
            if full_text is None:
                full_text = container.settings.ingest.full_text
            document, reason = abstract_document(paper), None
            if full_text:
                try:
                    stage = IngestStage.DOWNLOAD
                    data = container.source().download_pdf(paper)
                    stage = IngestStage.PARSE
                    document = container.parser().parse(paper, data)
                except ArxivScaledError as error:
                    reason = str(error)
                    logger.warning("%s: only the abstract is indexed. %s", paper.arxiv_id, reason)
                    run.error(stage, reason, paper.arxiv_id)
            stage = IngestStage.CHUNK
            labels = tuple(c.label for c in classifications)
            chunker = container.chunker()
            chunks = chunker.chunk(paper, document, labels) or chunker.chunk(
                paper, abstract_document(paper), labels
            )
            stage = IngestStage.INDEX
            count = container.indexer().index(paper, chunks)
        except (ConfigError, StorageError):
            # These faults are the same for every paper, so the run must stop.
            raise
        except Exception as error:
            # One bad paper must not stop the run.
            logger.exception("Ingestion of %s failed at stage %s.", paper.arxiv_id, stage)
            message = str(error) or type(error).__name__
            run.failed += 1
            run.error(stage, message, paper.arxiv_id)
            same = previous is not None and previous.paper.version == paper.version
            container.state().save(
                PaperRecord(
                    paper=paper,
                    status=PaperStatus.FAILED,
                    chunk_count=previous.chunk_count if previous else 0,
                    indexed_at=previous.indexed_at if previous else None,
                    error=f"{stage}: {message}",
                    attempts=(previous.attempts if same and previous else 0) + 1,
                )
            )
            return
        container.state().save(
            PaperRecord(
                paper=paper,
                status=PaperStatus.INDEXED,
                classifications=classifications,
                chunk_count=count,
                indexed_at=container.clock().now(),
                error=reason,
            )
        )
        run.chunks += count
        run.stored.append(paper.arxiv_id)
        if previous is not None and previous.chunk_count:
            run.updated += 1
        else:
            run.indexed += 1


def build_pipeline(container: "Container") -> DefaultPipeline:
    return DefaultPipeline(container)
