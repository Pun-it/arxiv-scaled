from datetime import timedelta
from threading import Event

import pytest

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError, SourceError, StorageError
from arxiv_scaled.core.models import IngestRequest, PaperStatus, SearchFilter
from arxiv_scaled.ingest.chunking import SectionChunker
from arxiv_scaled.ingest.classify import EmbeddingClassifier
from arxiv_scaled.ingest.lock import exclusive_lock
from arxiv_scaled.ingest.pdf import PdfiumParser
from arxiv_scaled.ingest.pipeline import DefaultPipeline
from arxiv_scaled.ingest.scheduler import DailyScheduler
from arxiv_scaled.ingest.state import SqliteStateStore


class FakeSource:
    def __init__(self, pdf: bytes) -> None:
        self.papers = []
        self.pdf = pdf
        self.queries = []
        self.broken_downloads: set[str] = set()
        self.fail_after: int | None = None

    def search(self, query):
        self.queries.append(query)
        papers = [p for p in self.papers if not query.ids or p.arxiv_id in query.ids]
        if query.since:
            papers = sorted(
                (p for p in papers if p.published >= query.since), key=lambda p: p.published
            )
        for number, paper in enumerate(papers):
            if number == self.fail_after:
                raise SourceError("arXiv is down.", "Try later.")
            yield paper

    def download_pdf(self, paper):
        if paper.arxiv_id in self.broken_downloads:
            raise SourceError("No PDF.", "Try later.")
        return self.pdf


class FakeIndexer:
    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self.chunks = {}
        self.embedded = 0
        self.bad: set[str] = set()

    def index(self, paper, chunks):
        if paper.arxiv_id in self.bad:
            raise RuntimeError("disk is full")
        self.embedder.embed_documents([c.text for c in chunks])
        self.embedded += len(chunks)
        self.chunks[paper.arxiv_id] = list(chunks)
        return len(chunks)


@pytest.fixture
def world(settings, fake_embedder, fake_clock, make_pdf):
    source = FakeSource(make_pdf([["1 Introduction", *["Sparse attention works well."] * 10]]))
    indexer = FakeIndexer(fake_embedder)
    container = Container(
        settings,
        overrides={
            "embedder": fake_embedder,
            "clock": fake_clock,
            "source": source,
            "indexer": indexer,
            "parser": PdfiumParser(5),
            "chunker": SectionChunker(1000, 100),
            "classifier": EmbeddingClassifier(fake_embedder, 2, 0.0),
        },
    )
    container._instances["state"] = SqliteStateStore(container.database())
    yield container, source, indexer
    container.close()


@pytest.fixture
def paper(make_paper, fake_clock):
    def make(number: int, hours_ago: int = 10, **changes):
        published = fake_clock.current - timedelta(hours=hours_ago)
        return make_paper(f"2601.{number:05d}", published=published, **changes)

    return make


def test_second_run_costs_no_embedding(world, paper) -> None:
    container, source, indexer = world
    source.papers = [paper(1)]
    first = DefaultPipeline(container).run()
    cost = indexer.embedded
    second = DefaultPipeline(container).run()
    assert (first.indexed, second.indexed, second.skipped) == (1, 0, 1)
    assert indexer.embedded == cost
    record = container.state().get("2601.00001")
    assert record.status is PaperStatus.INDEXED
    assert record.classifications and record.paper.categories == ("cs.LG", "cs.CL")
    labels = indexer.chunks["2601.00001"][0].metadata.labels
    assert labels == tuple(c.label for c in record.classifications)
    assert [r.run_id for r in container.state().list_runs()] == [second.run_id, first.run_id]


def test_new_version_replaces_and_old_version_does_not(world, paper) -> None:
    container, source, indexer = world
    source.papers = [paper(1)]
    DefaultPipeline(container).run()
    source.papers = [paper(1, version=2)]
    report = DefaultPipeline(container).run()
    assert (report.updated, report.indexed) == (1, 0)
    assert {c.version for c in indexer.chunks["2601.00001"]} == {2}
    source.papers = [paper(1, version=1)]
    assert DefaultPipeline(container).run(IngestRequest(force=True)).skipped == 1


def test_bad_paper_becomes_a_dead_letter_and_can_be_retried(world, paper) -> None:
    container, source, indexer = world
    source.papers = [paper(1), paper(2)]
    indexer.bad = {"2601.00001"}
    pipeline = DefaultPipeline(container)
    report = pipeline.run()
    assert (report.failed, report.indexed) == (1, 1)
    assert report.errors[0].stage == "index"
    pipeline.run()
    pipeline.run()
    assert container.state().get("2601.00001").attempts == 3
    assert pipeline.run().failed == 0
    indexer.bad = set()
    retried = pipeline.run(IngestRequest(retry_failed=True))
    assert (retried.indexed, retried.failed) == (1, 0)
    assert source.queries[-1].ids == ("2601.00001",)
    assert container.state().list_failed() == []
    assert pipeline.run(IngestRequest(retry_failed=True)).fetched == 0


def test_pdf_failure_indexes_the_abstract(world, paper) -> None:
    container, source, indexer = world
    source.papers = [paper(1)]
    source.broken_downloads = {"2601.00001"}
    report = DefaultPipeline(container).run()
    assert (report.indexed, report.errors[0].stage) == (1, "download")
    assert [c.section for c in indexer.chunks["2601.00001"]] == ["Abstract"]
    assert "No PDF" in container.state().get("2601.00001").error
    source.broken_downloads = set()
    DefaultPipeline(container).run(IngestRequest(retry_failed=True))
    assert [c.section for c in indexer.chunks["2601.00001"]] == ["1 Introduction"]


def test_shared_faults_stop_the_run(world, paper) -> None:
    container, source, indexer = world
    source.papers = [paper(1)]

    def index(*_):
        raise StorageError("Wrong model.", "Rebuild.")

    indexer.index = index
    with pytest.raises(StorageError):
        DefaultPipeline(container).run()
    assert container.state().get("2601.00001") is None


def test_limit_counts_new_papers_and_stop_ends_the_run(world, paper) -> None:
    container, source, _ = world
    source.papers = [paper(n, hours_ago=20 - n) for n in range(4)]
    pipeline = DefaultPipeline(container)
    first = pipeline.run(IngestRequest(max_papers=2))
    second = pipeline.run(IngestRequest(max_papers=2))
    assert (first.indexed, first.truncated) == (2, True)
    assert (second.indexed, second.skipped, second.truncated) == (2, 2, False)
    stop = Event()
    stop.set()
    assert pipeline.run(IngestRequest(force=True), stop).fetched == 0


def test_source_error_is_reported(world, paper) -> None:
    container, source, _ = world
    source.papers = [paper(1), paper(2)]
    source.fail_after = 1
    report = DefaultPipeline(container).run()
    assert (report.indexed, report.truncated) == (1, True)
    assert report.errors[0].stage == "fetch"


def test_daily_job_moves_the_watermark(world, paper, fake_clock, tmp_path) -> None:
    container, source, _ = world
    state = container.state()
    scheduler = DailyScheduler(container)
    container._instances["pipeline"] = DefaultPipeline(container)
    now = fake_clock.current
    scheduler.run_once()
    assert source.queries[-1].since == now - timedelta(days=2)
    assert state.get_watermark("ingest:cs.LG") == now
    fake_clock.current = now + timedelta(days=5)
    scheduler.run_once()
    # A missed week is covered, with an overlap for late papers.
    assert source.queries[-1].since == now - timedelta(days=2)


def test_truncated_daily_job_continues_and_failed_fetch_keeps_the_mark(
    world, paper, fake_clock, tmp_path
) -> None:
    container, source, _ = world
    container.settings.ingest.max_papers = 2
    state = container.state()
    scheduler = DailyScheduler(container)
    container._instances["pipeline"] = DefaultPipeline(container)
    for key in ("ingest:cs.LG", "ingest:cs.CL"):
        state.set_watermark(key, fake_clock.current - timedelta(days=8))
    source.papers = [paper(n, hours_ago=200 - n) for n in range(5)]
    scheduler.run_once()
    first_mark = state.get_watermark("ingest:cs.LG")
    assert first_mark == source.papers[1].published + timedelta(days=2)
    scheduler.run_once()
    assert source.queries[-1].since == source.papers[1].published
    scheduler.run_once()
    assert all(state.get(p.arxiv_id) for p in source.papers)
    mark = state.get_watermark("ingest:cs.LG")
    source.fail_after = 0
    source.papers = [paper(9, hours_ago=1)]
    fake_clock.current += timedelta(days=1)
    scheduler.run_once()
    assert state.get_watermark("ingest:cs.LG") == mark


def test_only_a_category_run_uses_the_default_window(world) -> None:
    container, source, _ = world
    container.pipeline().run(IngestRequest(text="attention"))
    assert source.queries[-1].since is None
    container.pipeline().run(IngestRequest(categories=("cs.LG",)))
    assert source.queries[-1].since is not None


def test_lock_stops_a_second_run(world) -> None:
    container, _, _ = world
    lock = container.settings.data_dir / "ingest.lock"
    with exclusive_lock(lock):
        for start in (DailyScheduler(container).run_once, container.pipeline().run):
            with pytest.raises(StorageError, match="active"):
                start()
    container.pipeline().run()


def test_next_run_and_clean_stop(world, fake_clock, tmp_path) -> None:
    container, source, _ = world
    container._instances["pipeline"] = DefaultPipeline(container)
    scheduler = DailyScheduler(container)
    assert scheduler.next_run() == fake_clock.current.replace(hour=6) + timedelta(days=1)

    class Stop(Event):
        def wait(self, timeout=None):
            if source.queries:
                self.set()
            fake_clock.sleep(timeout)
            return self.is_set()

    scheduler.run_forever(Stop())
    assert len(source.queries) == 1
    assert fake_clock.current.hour == 6

    container.settings.schedule.interval_hours = 2
    assert scheduler.next_run() == scheduler._last_started + timedelta(hours=2)


def test_state_filters_and_counts(world, paper) -> None:
    container, source, _ = world
    source.papers = [
        paper(1, hours_ago=30, authors=("Grace Hopper",)),
        paper(2, primary_category="cs.CL"),
    ]
    DefaultPipeline(container).run()
    state = container.state()
    assert [r.paper.arxiv_id for r in state.list_papers()] == ["2601.00002", "2601.00001"]
    assert [r.paper.arxiv_id for r in state.list_papers(limit=1, offset=1)] == ["2601.00001"]
    assert state.count_papers(SearchFilter(authors=("hopper",))) == 1
    assert state.count_by_category() == {"cs.CL": 1, "cs.LG": 1}
    assert state.delete("2601.00001") and not state.delete("2601.00001")


def test_builders_resolve_through_the_registry(settings, fake_embedder, tmp_path) -> None:
    settings.ingest.local_dir = tmp_path
    settings.ingest.enrich = True
    container = Container(settings, overrides={"embedder": fake_embedder})
    for name in ("source", "parser", "chunker", "state", "pipeline", "scheduler", "classifier"):
        assert getattr(container, name)()
    for kind, names in (("chunker", ("window", "semantic")), ("source", ("local",))):
        for name in names:
            assert container.registry.create(kind, name, container)
    for name in ("linear", "ensemble", "tfidf"):
        assert container.registry.create("classifier", name, container)
    with pytest.raises(ConfigError, match="LLM provider"):
        container.registry.create("classifier", "llm", container)
    container.close()
