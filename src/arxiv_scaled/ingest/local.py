import hashlib
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from arxiv_scaled.core.errors import ConfigError, DownloadLimitError, SourceError
from arxiv_scaled.core.models import Paper, SearchFilter, SourceQuery, parse_arxiv_id

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

logger = logging.getLogger(__name__)

SUFFIXES = (".pdf", ".md", ".txt")
_SIDECAR_FIELDS = ("title", "abstract", "authors", "categories", "published", "doi", "version")


class LocalSource:
    """Reads PDF, Markdown, and text files. An optional <name>.json file adds metadata."""

    def __init__(self, folder: Path, max_bytes: int) -> None:
        self.folder = folder.resolve()
        self.max_bytes = max_bytes

    def search(self, query: SourceQuery) -> Iterator[Paper]:
        if not self.folder.is_dir():
            raise SourceError(
                f"The folder '{self.folder}' does not exist.",
                "Set ARXIV_SCALED_INGEST__LOCAL_DIR to a folder with your files.",
            )
        wanted = SearchFilter(
            categories=query.categories,
            arxiv_ids=tuple(parse_arxiv_id(i)[0] for i in query.ids),
            authors=query.authors,
            published_after=query.since,
            published_before=query.until,
        )
        found = 0
        for path in sorted(self.folder.rglob("*")):
            if path.suffix.lower() not in SUFFIXES or not self._inside(path):
                continue
            try:
                paper = self._paper(path)
            except (OSError, ValueError, TypeError) as error:
                logger.warning("Skipped '%s' because its metadata is not valid: %s", path, error)
                continue
            text = f"{paper.title} {paper.abstract}".casefold()
            if wanted.matches(
                arxiv_id=paper.arxiv_id,
                categories=paper.categories,
                labels=(),
                authors=paper.authors,
                published=paper.published,
            ) and (not query.text or query.text.casefold() in text):
                yield paper
                found += 1
                if found >= query.max_results:
                    return

    def _inside(self, path: Path) -> bool:
        # A link must not lead out of the folder.
        return path.is_file() and path.resolve().is_relative_to(self.folder)

    def _paper(self, path: Path) -> Paper:
        sidecar = path.with_suffix(".json")
        extra: dict[str, Any] = {}
        if sidecar.is_file() and self._inside(sidecar):
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
            extra = {key: loaded[key] for key in _SIDECAR_FIELDS if key in loaded}
        try:
            arxiv_id = parse_arxiv_id(path.stem)[0]
        except ValueError:
            relative = path.relative_to(self.folder).as_posix()
            number = int(hashlib.sha256(relative.encode("utf-8")).hexdigest(), 16) % 10_000_000
            arxiv_id = f"local/{number:07d}"
        modified = datetime.fromtimestamp(path.stat().st_mtime, UTC)
        published = datetime.fromisoformat(extra["published"]) if "published" in extra else modified
        categories = tuple(extra.get("categories") or ("local",))
        uri = path.resolve().as_uri()
        return Paper(
            arxiv_id=arxiv_id,
            # The file time is the version, so an edited file replaces its chunks.
            version=extra.get("version") or max(1, int(path.stat().st_mtime)),
            title=extra.get("title") or path.stem,
            abstract=extra.get("abstract") or self._excerpt(path),
            authors=tuple(extra.get("authors") or ()),
            categories=categories,
            primary_category=categories[0],
            published=published if published.tzinfo else published.replace(tzinfo=UTC),
            updated=modified,
            doi=extra.get("doi"),
            abs_url=uri,
            pdf_url=uri,
        )

    def _excerpt(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            return ""
        with path.open(encoding="utf-8", errors="replace") as stream:
            return " ".join(stream.read(1500).split())

    def download_pdf(self, paper: Paper) -> bytes:
        # The ID finds the file again, so a paper record cannot name an arbitrary path.
        for path in self.folder.rglob("*"):
            found = path.suffix.lower() in SUFFIXES and self._inside(path)
            if found and path.resolve().as_uri() == paper.pdf_url:
                if path.stat().st_size > self.max_bytes:
                    raise DownloadLimitError(
                        f"'{path.name}' is larger than {self.max_bytes} bytes.",
                        "Raise ARXIV_SCALED_INGEST__MAX_PDF_BYTES.",
                    )
                return path.read_bytes()
        raise SourceError(
            f"The file for {paper.arxiv_id} is not in '{self.folder}'.", "Restore the file."
        )


def build_source(container: "Container") -> LocalSource:
    settings = container.settings.ingest
    if settings.local_dir is None:
        raise ConfigError(
            "The local source has no folder.", "Set ARXIV_SCALED_INGEST__LOCAL_DIR to a folder."
        )
    return LocalSource(settings.local_dir, settings.max_pdf_bytes)
