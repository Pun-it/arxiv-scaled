from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from arxiv_scaled.core.errors import (
    ConfigError,
    DownloadLimitError,
    SourceError,
    UnsafeURLError,
)
from arxiv_scaled.core.models import SourceQuery
from arxiv_scaled.ingest.arxiv import ArxivSource, build_search_query, parse_feed
from arxiv_scaled.ingest.http import Fetcher, RateLimiter

FEED = Path(__file__).with_name("feed.xml")
API = "https://export.arxiv.org/api/query"


def feed(ids: list[str], total: int) -> bytes:
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{i}v1</id><title>T {i}</title><summary>S</summary>"
        "<published>2026-01-10T00:00:00Z</published><updated>2026-01-10T00:00:00Z</updated>"
        '<category term="cs.LG"/></entry>'
        for i in ids
    )
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:o="http://a9.com/-/spec/opensearch/1.1/">'
        f"<o:totalResults>{total}</o:totalResults>{entries}</feed>"
    ).encode()


@pytest.fixture
def make_source(fake_clock, tmp_path):
    def make(handler, max_pdf_bytes: int = 1000) -> ArxivSource:
        client = httpx.Client(transport=httpx.MockTransport(handler))
        fetcher = Fetcher(client, RateLimiter(fake_clock, 3.0), ("export.arxiv.org",), 2)
        return ArxivSource(fetcher, API, max_pdf_bytes, tmp_path / "pdf")

    return make


def test_real_feed_has_new_and_old_ids_with_versions() -> None:
    papers, total, _ = parse_feed(FEED.read_bytes())
    assert [p.versioned_id for p in papers] == ["1706.03762v7", "math/0211159v1"]
    assert total == 2
    assert papers[0].primary_category == "cs.CL"
    assert papers[0].authors[0] == "Ashish Vaswani"
    assert papers[1].abstract.startswith("We present")
    assert papers[1].pdf_url == "https://export.arxiv.org/pdf/math/0211159v1"


def test_entity_declaration_is_rejected() -> None:
    bomb = b'<!DOCTYPE x [<!ENTITY a "aaaa">]><feed xmlns="http://www.w3.org/2005/Atom">&a;</feed>'
    with pytest.raises(SourceError, match="not safe"):
        parse_feed(bomb)


def test_error_entry_raises() -> None:
    body = (
        b'<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        b"<id>http://arxiv.org/api/errors#x</id><summary>incorrect id format</summary>"
        b"</entry></feed>"
    )
    with pytest.raises(SourceError, match="incorrect id format"):
        parse_feed(body)


def test_query_quotes_user_text_and_checks_categories() -> None:
    query = SourceQuery(
        categories=("cs.LG", "cs.CL"),
        text='x" OR cat:math.AG',
        authors=("Ada Example",),
        since=datetime(2026, 1, 1, tzinfo=UTC),
        until=datetime(2026, 1, 3, tzinfo=UTC),
    )
    assert build_search_query(query) == (
        '(cat:cs.LG OR cat:cs.CL) AND all:"x OR cat:math.AG" AND (au:"Ada Example")'
        " AND submittedDate:[202601010000 TO 202601030000]"
    )
    with pytest.raises(ConfigError):
        build_search_query(SourceQuery(categories=("cs.LG OR all:x",)))


def test_paging_waits_between_requests_and_retries_empty_page(make_source, fake_clock) -> None:
    pages = iter(
        [
            feed([f"2601.{n:05d}" for n in range(100)], 150),
            feed([], 150),
            feed([f"2601.{n:05d}" for n in range(100, 150)], 150),
        ]
    )
    starts = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(request.url.params["start"])
        return httpx.Response(200, content=next(pages))

    source = make_source(handler)
    source.fetcher.client.headers["x"] = "y"
    papers = list(source.search(SourceQuery(categories=("cs.LG",), max_results=500)))
    assert len(papers) == 150
    assert starts == ["0", "100", "100"]
    assert fake_clock.slept == [3.0, 3.0]


def test_ids_keep_versions_and_old_form(make_source) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params["id_list"])
        return httpx.Response(200, content=feed([], 0))

    list(make_source(handler).search(SourceQuery(ids=("arXiv:2601.00001v2", "math/0211159"))))
    assert seen == ["2601.00001v2,math/0211159"]


def test_retry_honors_retry_after(make_source, fake_clock) -> None:
    answers = iter(
        [
            httpx.Response(503, headers={"retry-after": "20"}),
            httpx.Response(200, content=feed(["2601.00001"], 1)),
        ]
    )
    source = make_source(lambda request: next(answers))
    assert len(list(source.search(SourceQuery(categories=("cs.LG",))))) == 1
    assert fake_clock.slept == [20.0]


def test_retry_stops_and_client_errors_do_not_retry(make_source) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429 if len(calls) < 4 else 404)

    source = make_source(handler)
    query = SourceQuery(categories=("cs.LG",))
    with pytest.raises(SourceError, match="429"):
        list(source.search(query))
    assert len(calls) == 3
    with pytest.raises(SourceError, match="404"):
        list(source.search(query))
    assert len(calls) == 4


def test_redirect_to_another_host_is_refused(make_source, make_paper) -> None:
    hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(302, headers={"location": "https://evil.example/a.pdf"})

    paper = make_paper(pdf_url="https://export.arxiv.org/pdf/2601.00001v1")
    with pytest.raises(UnsafeURLError):
        make_source(handler).download_pdf(paper)
    assert hosts == ["export.arxiv.org"]


def test_download_checks_size_and_content_and_caches(make_source, make_paper, tmp_path) -> None:
    paper = make_paper(pdf_url="https://export.arxiv.org/pdf/2601.00001v1")
    big = make_source(lambda r: httpx.Response(200, content=b"%PDF-" + b"x" * 2000))
    with pytest.raises(DownloadLimitError):
        big.download_pdf(paper)

    def chunks():
        yield b"%PDF-"
        yield b"x" * 2000

    with pytest.raises(DownloadLimitError):
        make_source(lambda r: httpx.Response(200, content=chunks())).download_pdf(paper)
    with pytest.raises(SourceError, match="not a PDF"):
        make_source(lambda r: httpx.Response(200, content=b"<html>")).download_pdf(paper)
    assert not list((tmp_path / "pdf").glob("*"))
    good = make_source(lambda r: httpx.Response(200, content=b"%PDF-ok"))
    assert good.download_pdf(paper) == b"%PDF-ok"
    offline = make_source(lambda r: httpx.Response(500))
    assert offline.download_pdf(paper) == b"%PDF-ok"
    assert [p.name for p in (tmp_path / "pdf").iterdir()] == ["2601.00001v1.pdf"]
