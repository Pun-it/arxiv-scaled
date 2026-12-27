import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree.ElementTree import Element, ParseError

import httpx
from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from arxiv_scaled.core.errors import SourceError
from arxiv_scaled.core.models import Paper, SourceQuery, parse_arxiv_id
from arxiv_scaled.core.taxonomy import check_categories
from arxiv_scaled.ingest.files import write_atomic
from arxiv_scaled.ingest.http import Fetcher, RateLimiter

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

logger = logging.getLogger(__name__)

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"
_SEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"
_PAGE_SIZE = 100
_MAX_FEED_BYTES = 20_000_000
_EMPTY_PAGE_RETRIES = 2


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def _phrase(value: str) -> str:
    # Quotes and backslashes would end the phrase and change the query.
    return '"' + _clean(value.replace('"', " ").replace("\\", " ")) + '"'


def build_search_query(query: SourceQuery) -> str:
    parts = []
    if query.categories:
        codes = check_categories(query.categories)
        parts.append("(" + " OR ".join(f"cat:{code}" for code in codes) + ")")
    if query.text:
        parts.append(f"all:{_phrase(query.text)}")
    if query.authors:
        parts.append("(" + " OR ".join(f"au:{_phrase(a)}" for a in query.authors) + ")")
    if query.since or query.until:
        start = query.since or datetime(1991, 1, 1, tzinfo=UTC)
        end = query.until or datetime(9999, 12, 31, tzinfo=UTC)
        window = " TO ".join(d.astimezone(UTC).strftime("%Y%m%d%H%M") for d in (start, end))
        parts.append(f"submittedDate:[{window}]")
    return " AND ".join(parts)


def _entry_to_paper(entry: Element) -> Paper:
    def text(name: str, namespace: str = _ATOM) -> str:
        return _clean(entry.findtext(f"{namespace}{name}"))

    arxiv_id, version = parse_arxiv_id(text("id"))
    categories = tuple(
        dict.fromkeys(c.get("term", "") for c in entry.findall(f"{_ATOM}category") if c.get("term"))
    )
    primary = entry.find(f"{_ARXIV}primary_category")
    primary_code = (primary.get("term") if primary is not None else None) or categories[0]
    version = version or 1
    return Paper(
        arxiv_id=arxiv_id,
        version=version,
        title=text("title"),
        abstract=text("summary"),
        authors=tuple(_clean(a.findtext(f"{_ATOM}name")) for a in entry.findall(f"{_ATOM}author")),
        categories=categories,
        primary_category=primary_code,
        published=datetime.fromisoformat(text("published")),
        updated=datetime.fromisoformat(text("updated")),
        doi=text("doi", _ARXIV) or None,
        journal_ref=text("journal_ref", _ARXIV) or None,
        comment=text("comment", _ARXIV) or None,
        abs_url=f"https://arxiv.org/abs/{arxiv_id}v{version}",
        pdf_url=f"https://export.arxiv.org/pdf/{arxiv_id}v{version}",
    )


def parse_feed(data: bytes) -> tuple[list[Paper], int, int]:
    """Returns the papers, the total result count, and the entry count of this page."""
    try:
        root = fromstring(data, forbid_dtd=True)
    except (ParseError, DefusedXmlException) as error:
        raise SourceError(
            f"arXiv returned XML that is not safe or not valid ({type(error).__name__}).",
            "Try again later.",
        ) from error
    entries = root.findall(f"{_ATOM}entry")
    papers = []
    for entry in entries:
        identifier = entry.findtext(f"{_ATOM}id") or ""
        if "/api/errors" in identifier:
            raise SourceError(
                f"arXiv rejected the query: {_clean(entry.findtext(f'{_ATOM}summary'))}.",
                "Correct the IDs or the search terms.",
            )
        try:
            papers.append(_entry_to_paper(entry))
        except (ValueError, IndexError) as error:
            logger.warning("Skipped a feed entry that is not complete (%r): %s", identifier, error)
    total = root.findtext(f"{_SEARCH}totalResults") or ""
    return papers, int(total) if total.isdigit() else len(entries), len(entries)


class ArxivSource:
    def __init__(
        self,
        fetcher: Fetcher,
        api_url: str,
        max_pdf_bytes: int,
        pdf_dir: Path,
    ) -> None:
        self.fetcher = fetcher
        self.api_url = api_url
        self.max_pdf_bytes = max_pdf_bytes
        self.pdf_dir = pdf_dir

    def _page(self, params: dict[str, str]) -> tuple[list[Paper], int, int]:
        return parse_feed(self.fetcher.get(self.api_url, _MAX_FEED_BYTES, params))

    def search(self, query: SourceQuery) -> Iterator[Paper]:
        if query.ids:
            yield from self._by_id(query)
            return
        search_query = build_search_query(query)
        if not search_query:
            raise SourceError(
                "The query has no category, text, author, date, or ID.",
                "Give at least one of them.",
            )
        start = empty = 0
        while start < query.max_results:
            size = min(_PAGE_SIZE, query.max_results - start)
            papers, total, count = self._page(
                {
                    "search_query": search_query,
                    "start": str(start),
                    "max_results": str(size),
                    "sortBy": "submittedDate",
                    # Oldest first in a date window, so a stopped run can resume.
                    "sortOrder": "ascending" if query.since else "descending",
                }
            )
            if count == 0:
                if start >= total:
                    return
                empty += 1
                # arXiv sometimes sends an empty page in the middle of the results.
                if empty > _EMPTY_PAGE_RETRIES:
                    raise SourceError(
                        f"arXiv sent empty pages at result {start} of {total}.", "Try again later."
                    )
                continue
            empty = 0
            yield from papers
            start += count
            if start >= total:
                return

    def _by_id(self, query: SourceQuery) -> Iterator[Paper]:
        try:
            references = [parse_arxiv_id(value) for value in query.ids]
        except ValueError as error:
            raise SourceError(str(error), "Correct the ID.") from error
        ids = [f"{i}v{v}" if v else i for i, v in references][: query.max_results]
        for offset in range(0, len(ids), _PAGE_SIZE):
            group = ids[offset : offset + _PAGE_SIZE]
            yield from self._page({"id_list": ",".join(group), "max_results": str(len(group))})[0]

    def download_pdf(self, paper: Paper) -> bytes:
        path = self.pdf_dir / f"{paper.versioned_id.replace('/', '_')}.pdf"
        if path.exists() and path.stat().st_size <= self.max_pdf_bytes:
            return path.read_bytes()
        data = self.fetcher.get(paper.pdf_url, self.max_pdf_bytes)
        if not data.startswith(b"%PDF-"):
            raise SourceError(
                f"The download for {paper.versioned_id} is not a PDF file.",
                "arXiv can need time to build the PDF. Run the retry later.",
            )
        write_atomic(path, data)
        return data

    def close(self) -> None:
        self.fetcher.client.close()


def build_source(container: "Container") -> ArxivSource:
    settings = container.settings.ingest
    client = httpx.Client(
        headers={"User-Agent": settings.user_agent},
        timeout=settings.timeout_seconds,
        limits=httpx.Limits(max_connections=1),
    )
    limiter = RateLimiter(container.clock(), settings.request_interval_seconds)
    fetcher = Fetcher(client, limiter, settings.allowed_hosts, settings.max_retries)
    return ArxivSource(
        fetcher, settings.api_url, settings.max_pdf_bytes, container.settings.data_dir / "pdf"
    )
