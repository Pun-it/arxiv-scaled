"""Saved watches. A run reports each matching paper one time only."""

import re
from typing import TYPE_CHECKING

from arxiv_scaled.core.errors import ConfigError, NotFoundError
from arxiv_scaled.core.models import Paper, PaperStatus, SearchFilter

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}")


def matches(words: str, paper: Paper) -> bool:
    text = f"{paper.title} {paper.abstract}".casefold()
    # A word matches at its start, so "agent" also finds "agents".
    return all(re.search(rf"\b{re.escape(w)}", text) for w in words.casefold().split())


class Watches:
    def __init__(self, container: "Container") -> None:
        self._container = container
        with container.database().transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS research_watches "
                "(name TEXT PRIMARY KEY, query TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS research_seen (name TEXT NOT NULL "
                "REFERENCES research_watches(name) ON DELETE CASCADE, "
                "arxiv_id TEXT NOT NULL, PRIMARY KEY (name, arxiv_id))"
            )

    def _parse(self, query: str) -> tuple[str, SearchFilter]:
        parse = self._container.registry.create("query_parser", "default", self._container)
        words, filter = parse(query, SearchFilter())
        if filter.min_citations is not None or filter.sections:
            raise ConfigError(
                "A watch cannot filter by citations or sections.", "Remove that filter."
            )
        if not words and filter.is_empty:
            raise ConfigError("The watch query is empty.", "Give words or filters.")
        return words, filter

    def add(self, name: str, query: str) -> None:
        if not _NAME.fullmatch(name):
            raise ConfigError(
                f"'{name}' is not a watch name.", "Use letters, digits, spaces, dots, or dashes."
            )
        self._parse(query)
        with self._container.database().transaction() as connection:
            connection.execute("DELETE FROM research_watches WHERE name = ?", (name,))
            connection.execute("INSERT INTO research_watches VALUES (?, ?)", (name, query))

    def queries(self) -> dict[str, str]:
        with self._container.database().read() as connection:
            rows = connection.execute("SELECT * FROM research_watches ORDER BY name").fetchall()
        return {row["name"]: row["query"] for row in rows}

    def remove(self, name: str) -> None:
        with self._container.database().transaction() as connection:
            cursor = connection.execute("DELETE FROM research_watches WHERE name = ?", (name,))
        if not cursor.rowcount:
            raise NotFoundError(f"There is no watch '{name}'.", "Run: arxiv-scaled watch list")

    # Returns only the matches that no earlier run returned.
    def run(self, name: str) -> list[Paper]:
        query = self.queries().get(name)
        if query is None:
            raise NotFoundError(f"There is no watch '{name}'.", "Run: arxiv-scaled watch list")
        words, filter = self._parse(query)
        records = self._container.state().list_papers(filter, limit=None)
        with self._container.database().transaction() as connection:
            rows = connection.execute(
                "SELECT arxiv_id FROM research_seen WHERE name = ?", (name,)
            ).fetchall()
            seen = {row["arxiv_id"] for row in rows}
            new = [
                r.paper
                for r in records
                if r.status is PaperStatus.INDEXED
                and r.paper.arxiv_id not in seen
                and matches(words, r.paper)
            ]
            connection.executemany(
                "INSERT INTO research_seen VALUES (?, ?)", [(name, p.arxiv_id) for p in new]
            )
        return new
