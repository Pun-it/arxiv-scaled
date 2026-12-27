import re
from bisect import bisect_right
from collections.abc import Callable
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np

from arxiv_scaled.core.models import Chunk, Paper, ParsedDocument, Section
from arxiv_scaled.core.ports import Embedder
from arxiv_scaled.ingest.pdf import REFERENCES_TITLE

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

Span = tuple[int, int]
Length = Callable[[str], int]

_SEPARATORS = (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+")
_TOKEN = re.compile(r"\w+|[^\w\s]")
_JOIN = "\n\n"


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


def _pieces(text: str, span: Span, size: int, length: Length, level: int = 0) -> list[Span]:
    start, end = span
    if length(text[start:end]) <= size:
        return [span]
    if level == len(_SEPARATORS):
        # One word is longer than the limit. A token is at least one character.
        return [(i, min(i + size, end)) for i in range(start, end, size)]
    cuts = [m.end() for m in re.compile(_SEPARATORS[level]).finditer(text, start, end)]
    bounds = [start, *(c for c in cuts if c < end), end]
    result: list[Span] = []
    for piece in pairwise(bounds):
        result.extend(_pieces(text, piece, size, length, level + 1))
    return result


def split_recursive(text: str, span: Span, size: int, overlap: int, length: Length) -> list[Span]:
    pieces = _pieces(text, span, size, length)
    chunks: list[Span] = []
    first = 0
    while first < len(pieces):
        last = first
        while (
            last + 1 < len(pieces) and length(text[pieces[first][0] : pieces[last + 1][1]]) <= size
        ):
            last += 1
        chunks.append((pieces[first][0], pieces[last][1]))
        if last == len(pieces) - 1:
            break
        back = last + 1
        while back - 1 > first and length(text[pieces[back - 1][0] : pieces[last][1]]) <= overlap:
            back -= 1
        first = back
    return chunks


class _Document:
    def __init__(self, document: ParsedDocument) -> None:
        self.sections: list[Section] = [s for s in document.sections if s.title != REFERENCES_TITLE]
        self.starts: list[int] = []
        offset = 0
        # Offsets count the references too, so they match the full document.
        kept: list[str] = []
        for section in document.sections:
            if section.title != REFERENCES_TITLE:
                self.starts.append(offset)
            kept.append(section.text)
            offset += len(section.text) + len(_JOIN)
        self.text = _JOIN.join(kept)

    def spans(self) -> list[Span]:
        return [(a, a + len(s.text)) for a, s in zip(self.starts, self.sections, strict=True)]

    def chunks(self, paper: Paper, spans: list[Span], labels: tuple[str, ...]) -> list[Chunk]:
        result: list[Chunk] = []
        for start, end in spans:
            raw = self.text[start:end]
            start += len(raw) - len(raw.lstrip())
            text = raw.strip()
            if not text:
                continue
            index = bisect_right(self.starts, start) - 1
            section = self.sections[index]
            page = section.page_start
            if page is not None:
                page += bisect_right(section.page_breaks, start - self.starts[index])
            result.append(
                Chunk.build(
                    paper,
                    len(result),
                    text,
                    section=section.title,
                    page_start=page,
                    labels=labels,
                    char_start=start,
                    char_end=start + len(text),
                )
            )
        return result


class SectionChunker:
    def __init__(self, size: int, overlap: int, length: Length = len) -> None:
        self.size, self.overlap, self.length = size, overlap, length

    def chunk(
        self, paper: Paper, document: ParsedDocument, labels: tuple[str, ...] = ()
    ) -> list[Chunk]:
        view = _Document(document)
        spans = [
            piece
            for span in view.spans()
            for piece in split_recursive(view.text, span, self.size, self.overlap, self.length)
        ]
        return view.chunks(paper, spans, labels)


class WindowChunker(SectionChunker):
    """Recursive split that can cross a section boundary."""

    def chunk(
        self, paper: Paper, document: ParsedDocument, labels: tuple[str, ...] = ()
    ) -> list[Chunk]:
        view = _Document(document)
        # A removed reference section ends a run of text.
        runs: list[Span] = []
        for start, end in view.spans():
            if runs and start == runs[-1][1] + len(_JOIN):
                runs[-1] = (runs[-1][0], end)
            else:
                runs.append((start, end))
        spans = [
            piece
            for run in runs
            for piece in split_recursive(view.text, run, self.size, self.overlap, self.length)
        ]
        return view.chunks(paper, spans, labels)


class SemanticChunker:
    """Splits a section where two adjacent sentences have distant embeddings."""

    def __init__(
        self, embedder: Embedder, size: int, percentile: float, length: Length = len
    ) -> None:
        self.embedder = embedder
        self.size, self.percentile, self.length = size, percentile, length

    def chunk(
        self, paper: Paper, document: ParsedDocument, labels: tuple[str, ...] = ()
    ) -> list[Chunk]:
        view = _Document(document)
        spans = [piece for span in view.spans() for piece in self._split(view.text, span)]
        return view.chunks(paper, spans, labels)

    def _split(self, text: str, span: Span) -> list[Span]:
        start, end = span
        cuts = [m.end() for m in re.compile(_SEPARATORS[2]).finditer(text, start, end)]
        bounds = [start, *(c for c in cuts if c < end), end]
        sentences = [
            piece
            for pair in pairwise(bounds)
            for piece in _pieces(text, pair, self.size, self.length)
        ]
        if len(sentences) < 2:
            return sentences
        vectors = self.embedder.embed_documents([text[a:b] for a, b in sentences])
        distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = np.percentile(distances, self.percentile)
        groups = [sentences[0]]
        for (a, b), distance in zip(sentences[1:], distances, strict=True):
            joined = (groups[-1][0], b)
            if distance > threshold or self.length(text[joined[0] : joined[1]]) > self.size:
                groups.append((a, b))
            else:
                groups[-1] = joined
        return groups


def _length(container: "Container") -> Length:
    return count_tokens if container.settings.ingest.chunk_unit == "tokens" else len


def build_section_chunker(container: "Container") -> SectionChunker:
    settings = container.settings.ingest
    return SectionChunker(settings.chunk_size, settings.chunk_overlap, _length(container))


def build_window_chunker(container: "Container") -> WindowChunker:
    settings = container.settings.ingest
    return WindowChunker(settings.chunk_size, settings.chunk_overlap, _length(container))


def build_semantic_chunker(container: "Container") -> SemanticChunker:
    settings = container.settings.ingest
    return SemanticChunker(
        container.embedder(),
        settings.chunk_size,
        settings.semantic_percentile,
        _length(container),
    )
