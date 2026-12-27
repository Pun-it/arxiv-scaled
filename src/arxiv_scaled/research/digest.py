"""A digest for each topic: rank the new papers, drop near-duplicates, write Markdown or HTML."""

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import Paper, PaperStatus, SearchFilter
from arxiv_scaled.core.ports import Vectors

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# Characters that can start a link, an image, a tag, or emphasis in Markdown.
_MARKDOWN = re.compile(r"([\\`*_\[\]<>|#])")


@dataclass(frozen=True)
class Entry:
    paper: Paper
    score: float
    summary: str
    # IDs of near-duplicates that this entry stands for.
    duplicates: tuple[str, ...] = ()


@dataclass(frozen=True)
class Digest:
    topic: str
    since: datetime
    until: datetime
    entries: tuple[Entry, ...]


def rank(
    scores: Sequence[float], vectors: Vectors, limit: int, threshold: float
) -> list[tuple[int, list[int]]]:
    """Returns (index, indexes of its near-duplicates), best score first."""
    kept: list[tuple[int, list[int]]] = []
    for index in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
        twin = next((d for k, d in kept if float(vectors[k] @ vectors[index]) >= threshold), None)
        if twin is not None:
            twin.append(index)
        elif len(kept) < limit:
            kept.append((index, []))
    return kept


def _summary(abstract: str) -> str:
    return " ".join(_SENTENCE.split(" ".join(abstract.split()))[:2])[:400]


def build_digest(
    container: "Container", topic: str, days: int | None = None, limit: int = 10
) -> Digest:
    parse = container.registry.create("query_parser", "default", container)
    words, filter = parse(topic, SearchFilter())
    if not words:
        raise ConfigError("The digest topic has no words.", "Write a topic, such as 'agents'.")
    if filter.min_citations is not None:
        raise ConfigError("A digest cannot filter by citations.", "Remove min_citations.")
    until = container.clock().now()
    since = until - timedelta(days=days or container.settings.research.digest_days)
    if filter.published_after is None:
        filter = filter.model_copy(update={"published_after": since})
    records = container.state().list_papers(filter, limit=None)
    papers = [r.paper for r in records if r.status is PaperStatus.INDEXED]
    entries: tuple[Entry, ...] = ()
    if papers:
        embedder = container.embedder()
        vectors = embedder.embed_documents([f"{p.title}\n{p.abstract}" for p in papers])
        scores = np.asarray(vectors @ embedder.embed_query(words), dtype=float).tolist()
        threshold = container.settings.retrieval.duplicate_threshold
        entries = tuple(
            Entry(
                papers[i],
                scores[i],
                _summary(papers[i].abstract),
                tuple(papers[d].arxiv_id for d in twins),
            )
            for i, twins in rank(scores, vectors, limit, threshold)
        )
    return Digest(topic, filter.published_after or since, until, entries)


def _md(text: str) -> str:
    return _MARKDOWN.sub(r"\\\1", " ".join(text.split()))


def _url(url: str) -> str:
    safe = url.startswith("https://") and not set(url) & set(' ()<>"')
    return url if safe else ""


def _meta(entry: Entry) -> str:
    authors = ", ".join(entry.paper.authors[:4]) + (
        " et al." if len(entry.paper.authors) > 4 else ""
    )
    return (
        f"{authors} | {entry.paper.primary_category} | {entry.paper.published:%Y-%m-%d} | "
        f"score {entry.score:.2f}"
    )


def to_markdown(digest: Digest) -> str:
    lines = [
        f"# Digest: {_md(digest.topic)}",
        "",
        f"Papers from {digest.since:%Y-%m-%d} to {digest.until:%Y-%m-%d}.",
        "",
    ]
    if not digest.entries:
        lines.append("No new paper is in this window.")
    for number, entry in enumerate(digest.entries, start=1):
        link = _url(entry.paper.abs_url)
        title = _md(entry.paper.title)
        lines.append(f"## {number}. " + (f"[{title}]({link})" if link else title))
        lines += ["", _md(_meta(entry)), "", _md(entry.summary), ""]
        if entry.duplicates:
            lines += [f"Near-duplicates: {', '.join(entry.duplicates)}", ""]
    return "\n".join(lines).rstrip() + "\n"


def to_html(digest: Digest) -> str:
    esc = html.escape
    items = []
    for entry in digest.entries:
        link = _url(entry.paper.abs_url)
        title = esc(entry.paper.title)
        if link:
            title = f'<a href="{esc(link)}" rel="noopener noreferrer">{title}</a>'
        twins = ""
        if entry.duplicates:
            twins = f"<p>Near-duplicates: {esc(', '.join(entry.duplicates))}</p>"
        items.append(
            f"<li><h2>{title}</h2><p><small>{esc(_meta(entry))}</small></p>"
            f"<p>{esc(entry.summary)}</p>{twins}</li>"
        )
    body = f"<ol>{''.join(items)}</ol>" if items else "<p>No new paper is in this window.</p>"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Digest: {esc(digest.topic)}</title></head><body>"
        f"<h1>Digest: {esc(digest.topic)}</h1>"
        f"<p>Papers from {digest.since:%Y-%m-%d} to {digest.until:%Y-%m-%d}.</p>"
        f"{body}</body></html>\n"
    )


def write_digest(
    container: "Container", digest: Digest, directory: Path | None = None
) -> list[Path]:
    target = directory or container.settings.research.output_dir
    target = target or container.settings.data_dir / "digests"
    target.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", digest.topic.lower()).strip("-")[:60] or "topic"
    stem = f"{digest.until:%Y-%m-%d}-{slug}"
    markdown, page = target / f"{stem}.md", target / f"{stem}.html"
    markdown.write_text(to_markdown(digest), encoding="utf-8")
    page.write_text(to_html(digest), encoding="utf-8")
    return [markdown, page]
