import re
import threading
from collections import Counter
from typing import TYPE_CHECKING

import pypdfium2

from arxiv_scaled.core.errors import ParseError
from arxiv_scaled.core.models import Paper, ParsedDocument, Section

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

REFERENCES_TITLE = "References"

# pdfium is not thread-safe.
_PDFIUM_LOCK = threading.Lock()
_STAMP = re.compile(r"^arXiv:\S+\s+\[[^\]]+\].*$")
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s+of\s+\d{1,4})?$", re.IGNORECASE)
_NAMED = re.compile(
    r"^(?:\d{1,2}\.?\s+|[IVX]{1,5}\.\s+)?"
    r"(abstract|introduction|related work|background|methods?|methodology|approach|experiments?|"
    r"evaluation|results|discussion|limitations|conclusions?|references|bibliography|"
    r"acknowledge?ments?|appendix(?:\s+[A-Z])?)\s*:?$",
    re.IGNORECASE,
)
_NUMBERED = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,5}\.|[A-H](?:\.\d)?)\s+[A-Z](?:[a-z-]|[A-Z]{2})"
)
_LETTERED = re.compile(r"^[A-H](?:\.\d)?\s")
_APPENDIX = re.compile(r"^(?:appendix\b.*|supplementary\b.*|A\s+[A-Z][a-z][^.,]*)$", re.IGNORECASE)
_EDGE_LINES = 2
_MIN_TEXT = 200


def _edge_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.casefold())


def remove_headers_footers(pages: list[list[str]]) -> list[list[str]]:
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update({_edge_key(x) for x in lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]})
    threshold = max(3, (len(pages) + 1) // 2)
    repeated = {key for key, count in counts.items() if count >= threshold}
    cleaned = []
    for lines in pages:
        kept = []
        for index, line in enumerate(lines):
            edge = index < _EDGE_LINES or index >= len(lines) - _EDGE_LINES
            if _STAMP.match(line) or (
                edge and (_edge_key(line) in repeated or _PAGE_NUMBER.match(line))
            ):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


def join_lines(lines: list[str]) -> str:
    text = "\n".join(lines)

    def repair(match: re.Match[str]) -> str:
        head, tail = match[1], match[2]
        # "state-of-" keeps its hyphen, because the word is a compound.
        return f"{head}-{tail}" if "-" in head else head + tail

    return re.sub(r"([A-Za-z]+(?:-[A-Za-z]+)*)-\n([a-z]+)", repair, text)


def _heading(line: str, current: str) -> str | None:
    named = _NAMED.match(line)
    if named:
        word = named[1].casefold()
        if word in ("references", "bibliography"):
            return REFERENCES_TITLE
        return line.rstrip(":")
    if current == REFERENCES_TITLE:
        return line if len(line) <= 80 and _APPENDIX.match(line) else None
    # A paper title can start with "A". An appendix letter comes after other headings.
    if not current and _LETTERED.match(line):
        return None
    words = line.split()
    if len(words) <= 10 and len(line) <= 80 and _NUMBERED.match(line) and line[-1] not in ".,;:":
        return line
    return None


def split_sections(pages: list[list[str]]) -> tuple[Section, ...]:
    sections: list[Section] = []
    title = ""
    parts: list[tuple[int, list[str]]] = []

    def flush() -> None:
        text = ""
        start = 0
        breaks: list[int] = []
        for page, lines in parts:
            body = join_lines(lines).strip()
            if not body:
                continue
            if not text:
                text, start = body, page
                continue
            # A word can continue on the next page.
            split_word = re.search(r"[a-z]-$", text) and body[0].islower()
            text = text[:-1] if split_word else text + "\n"
            breaks.extend([len(text)] * (page - start - len(breaks)))
            text += body
        if text:
            sections.append(
                Section(title=title, text=text, page_start=start, page_breaks=tuple(breaks))
            )

    for number, lines in enumerate(pages, start=1):
        parts.append((number, []))
        for line in lines:
            heading = _heading(line, title)
            if heading is None:
                parts[-1][1].append(line)
                continue
            flush()
            title, parts = heading, [(number, [])]
    flush()
    return tuple(sections)


def _markdown_sections(text: str) -> tuple[Section, ...]:
    sections = []
    title = ""
    body: list[str] = []
    for line in [*text.splitlines(), "# "]:
        heading = re.match(r"^#{1,6}\s+(.*)$", line)
        if heading is None:
            body.append(line)
            continue
        if joined := "\n".join(body).strip():
            sections.append(Section(title=title, text=joined))
        title, body = heading[1].strip(), []
        if title.casefold() in ("references", "bibliography"):
            title = REFERENCES_TITLE
    return tuple(sections)


def _clean_characters(text: str) -> str:
    # Lone surrogates and NUL characters break the database and the hash.
    return text.encode("utf-8", "replace").decode("utf-8").replace("\x00", "")


class PdfiumParser:
    def __init__(self, max_pages: int) -> None:
        self.max_pages = max_pages

    def parse(self, paper: Paper, data: bytes) -> ParsedDocument:
        if not data.startswith(b"%PDF-"):
            return self._parse_text(paper, data)
        pages: list[list[str]] = []
        with _PDFIUM_LOCK:
            try:
                document = pypdfium2.PdfDocument(data)
                try:
                    total = len(document)
                    for index in range(min(total, self.max_pages)):
                        page = document[index]
                        text_page = page.get_textpage()
                        raw = _clean_characters(text_page.get_text_bounded())
                        text_page.close()
                        page.close()
                        # pdfium marks a hyphen at a line end with U+0002 or U+FFFE.
                        raw = re.sub("[\x02\ufffe](?:\r?\n)?", "-\n", raw)
                        pages.append([x.strip() for x in raw.splitlines() if x.strip()])
                finally:
                    document.close()
            except pypdfium2.PdfiumError as error:
                raise ParseError(
                    f"The PDF of {paper.versioned_id} cannot be read ({error}).",
                    "The abstract is indexed instead.",
                ) from error
        sections = split_sections(remove_headers_footers(pages))
        if sum(len(s.text) for s in sections) < _MIN_TEXT:
            raise ParseError(
                f"The PDF of {paper.versioned_id} has almost no text.",
                "It can be a scan. The abstract is indexed instead.",
            )
        return ParsedDocument(
            arxiv_id=paper.arxiv_id,
            version=paper.version,
            sections=sections,
            page_count=total,
            truncated=total > self.max_pages,
        )

    def _parse_text(self, paper: Paper, data: bytes) -> ParsedDocument:
        # Only the local source can give a text file.
        is_text = paper.pdf_url.startswith("file:") and not paper.pdf_url.endswith(".pdf")
        if not is_text:
            raise ParseError(
                f"The file of {paper.versioned_id} is not a PDF.",
                "The abstract is indexed instead.",
            )
        sections = _markdown_sections(_clean_characters(data.decode("utf-8-sig", "replace")))
        if not sections:
            raise ParseError(f"The file of {paper.versioned_id} is empty.", "Add text to it.")
        return ParsedDocument(
            arxiv_id=paper.arxiv_id, version=paper.version, sections=sections, page_count=0
        )


def build_parser(container: "Container") -> PdfiumParser:
    return PdfiumParser(container.settings.ingest.max_pages)
