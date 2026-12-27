from datetime import datetime

import pytest

from arxiv_scaled.citations.search import CitedRetriever
from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import CreditBudgetError
from arxiv_scaled.core.models import (
    Chunk,
    PaperRecord,
    PaperStatus,
    RetrievalRequest,
    SearchFilter,
    Work,
)
from arxiv_scaled.core.settings import Settings

FIRST, SECOND, THIRD = "2601.00001", "2601.00002", "2601.00003"


class FakeSource:
    def __init__(self, works):
        self.works = works
        self.requests = []
        self.stop_after = None

    def _send(self, batch):
        if self.stop_after is not None and len(self.requests) >= self.stop_after:
            raise CreditBudgetError("The budget is used up.", "Run it again tomorrow.")
        self.requests.append(list(batch))

    def by_arxiv(self, arxiv_ids):
        if arxiv_ids:
            self._send(arxiv_ids)
            yield list(arxiv_ids), [w for w in self.works if w.arxiv_id in arxiv_ids]

    def by_id(self, work_ids):
        if work_ids:
            self._send(work_ids)
            yield list(work_ids), [w for w in self.works if w.openalex_id in work_ids]

    def citing(self, work_ids, limit):
        self._send(work_ids)
        found = [w for w in self.works if set(w.referenced_works) & set(work_ids)]
        return found[:limit]

    def credits_used_today(self):
        return len(self.requests)


def work(number, arxiv_id=None, count=None, refs=(), title="A title", **extra):
    return Work(
        openalex_id=f"W{number}",
        arxiv_id=arxiv_id,
        cited_by_count=count,
        referenced_works=tuple(f"W{n}" for n in refs),
        title=title,
        published=datetime(2026, 1, 10).date(),
        **extra,
    )


WORKS = [
    work(1, FIRST, count=10, refs=(2, 9)),
    work(2, SECOND, count=90, refs=(9,)),
    work(3, THIRD),
    work(9, "1706.03762", count=1000, title="Attention Is All You Need"),
]


@pytest.fixture
def source():
    return FakeSource(list(WORKS))


@pytest.fixture
def library(tmp_path, fake_embedder, fake_clock, make_paper, source):
    container = Container(
        Settings(data_dir=tmp_path / "data", citations={"min_cohort": 2}),
        overrides={"embedder": fake_embedder, "clock": fake_clock, "citation_source": source},
    )
    for arxiv_id in (FIRST, SECOND, THIRD):
        paper = make_paper(arxiv_id)
        chunks = [Chunk.build(paper, 0, f"Sparse attention study {arxiv_id[-1]}.")]
        container.indexer().index(paper, chunks)
        container.state().save(PaperRecord(paper=paper, status=PaperStatus.INDEXED, chunk_count=1))
    yield container
    container.close()


def test_openalex_references_link_two_local_papers(library):
    report = library.citations().sync()
    assert (report.found, report.references, report.stopped) == (3, 1, None)
    assert library.citations().direct_citations() == [(FIRST, SECOND)]


def test_sync_is_incremental(library, source, fake_clock):
    library.citations().sync()
    count = len(source.requests)
    library.citations().sync()
    assert len(source.requests) == count
    fake_clock.sleep(31 * 86_400)
    library.citations().sync()
    assert sorted(source.requests[count]) == [FIRST, SECOND, THIRD]


def test_a_stopped_sync_continues_later(library, source):
    source.stop_after = 1
    assert "budget" in library.citations().sync().stopped
    source.stop_after = None
    report = library.citations().sync()
    assert report.requested == 0 and report.references == 1


def test_the_work_with_more_citations_wins(library, source):
    source.works.append(work(50, FIRST, count=500))
    assert library.citations().sync([FIRST]).duplicates == (FIRST,)
    assert library.citations().impacts([FIRST])[FIRST].citation_count == 500
    # The references of both works stay.
    assert library.citations().direct_citations() == [(FIRST, SECOND)]


def test_unknown_count_is_not_zero(library):
    library.citations().sync()
    impacts = library.citations().impacts([FIRST, SECOND, THIRD])
    assert impacts[THIRD].citation_count is None and impacts[THIRD].percentile is None
    assert (impacts[FIRST].percentile, impacts[SECOND].percentile) == (0.25, 0.75)
    assert library.citations().cited_at_least(0) == [FIRST, SECOND]


def ask(library, query, **extra):
    return library.retriever().retrieve(RetrievalRequest(query=query, **extra))


def test_search_filters_and_sorts_by_citations(library):
    library.citations().sync()
    assert isinstance(library.retriever(), CitedRetriever)
    hits = ask(library, "sparse attention sort:citations")
    assert [h.chunk.arxiv_id for h in hits] == [SECOND, FIRST, THIRD]
    assert hits[0].impact.citation_count == 90
    assert [h.chunk.arxiv_id for h in ask(library, "sparse min_citations:50")] == [SECOND]
    assert ask(library, "sparse min_citations:5000") == []
    only_first = SearchFilter(arxiv_ids=(FIRST,))
    assert ask(library, "sparse min_citations:50", filter=only_first) == []


def test_retracted_papers_carry_a_warning(library, source):
    source.works = [work(1, FIRST, count=1, retracted=True)]
    library.citations().sync([FIRST])
    (hit,) = ask(library, f"sparse id:{FIRST}")
    assert "retracted" in hit.impact.warning


def test_map_expands_both_directions_and_exports(library, source, tmp_path):
    source.works.append(work(60, "2602.00001", count=3, refs=(1,), title="=cmd </script>"))
    built = library.citations().build_map([FIRST], max_nodes=10)
    assert {n.paper for n in built.nodes} == {FIRST, SECOND, "1706.03762", "2602.00001"}
    assert ("2602.00001", FIRST) in built.edges and (FIRST, "1706.03762") in built.edges
    assert built.main_path == ("1706.03762", FIRST, "2602.00001")
    paths = library.citations().export_map(built, tmp_path / "map")
    html = paths[-1].read_text(encoding="utf-8")
    assert "=cmd </script>" not in html and "=cmd \\u003c/script>" in html
    assert "'=cmd" in (tmp_path / "map" / "nodes.csv").read_text(encoding="utf-8")


def test_map_respects_the_node_and_credit_limits(library, source):
    built = library.citations().build_map([FIRST], max_nodes=2)
    assert len(built.nodes) == 2 and "limit of 2 papers" in " ".join(built.notes)
    used = len(source.requests)
    built = library.citations().build_map([FIRST], max_credits=0)
    assert len(source.requests) == used


def test_missing_papers_that_the_library_cites(library):
    library.citations().sync()
    (missing,) = library.citations().missing_papers()
    assert (missing.arxiv_id, missing.cited_by_library) == ("1706.03762", 2)


def test_pipeline_enrichment_sends_one_batch(library, source, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("one", "two"):
        (folder / f"{name}.md").write_text(f"# {name}\n\nText of {name}.", encoding="utf-8")
    settings = library.settings.ingest
    settings.enrich, settings.source, settings.local_dir = True, "local", folder
    library.settings.classify.min_score = 1.0
    report = library.pipeline().run()
    assert report.indexed == 2
    assert len(source.requests) == 1 and len(source.requests[0]) == 2
