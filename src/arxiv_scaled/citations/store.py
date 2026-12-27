from collections.abc import Iterable, Sequence
from datetime import date, datetime

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import CitationContext, Work

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS citations_works (openalex_id TEXT PRIMARY KEY, arxiv_id TEXT,"
    " record TEXT NOT NULL, fetched_at TEXT NOT NULL)",
    # A key is an OpenAlex ID or an arXiv ID. The graph maps both to one node.
    "CREATE TABLE IF NOT EXISTS citations_edges (citing TEXT NOT NULL, cited TEXT NOT NULL,"
    " origin TEXT NOT NULL, PRIMARY KEY (citing, cited, origin))",
    "CREATE TABLE IF NOT EXISTS citations_snapshots (openalex_id TEXT NOT NULL,"
    " day TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY (openalex_id, day))",
    "CREATE TABLE IF NOT EXISTS citations_lookups (key TEXT PRIMARY KEY, checked_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS citations_contexts (citing TEXT NOT NULL, cited TEXT,"
    " position INTEGER NOT NULL, record TEXT NOT NULL, PRIMARY KEY (citing, position))",
)


class CitationStore:
    def __init__(self, database: Database) -> None:
        self.database = database
        with database.transaction() as connection:
            for statement in _SCHEMA:
                connection.execute(statement)

    def save_works(self, works: Iterable[Work], now: datetime) -> None:
        with self.database.transaction() as connection:
            for work in works:
                connection.execute(
                    "INSERT OR REPLACE INTO citations_works VALUES (?, ?, ?, ?)",
                    (work.openalex_id, work.arxiv_id, work.model_dump_json(), now.isoformat()),
                )
                connection.execute(
                    "DELETE FROM citations_edges WHERE citing = ? AND origin = 'openalex'",
                    (work.openalex_id,),
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO citations_edges VALUES (?, ?, 'openalex')",
                    [(work.openalex_id, cited) for cited in work.referenced_works],
                )
                # An unknown count makes no snapshot. It is not zero.
                if work.cited_by_count is not None:
                    connection.execute(
                        "INSERT OR REPLACE INTO citations_snapshots VALUES (?, ?, ?)",
                        (work.openalex_id, now.date().isoformat(), work.cited_by_count),
                    )

    def works(self) -> list[tuple[Work, date]]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT record, fetched_at FROM citations_works ORDER BY openalex_id"
            ).fetchall()
        return [
            (
                Work.model_validate_json(row["record"]),
                datetime.fromisoformat(row["fetched_at"]).date(),
            )
            for row in rows
        ]

    def edges(self) -> list[tuple[str, str]]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT DISTINCT citing, cited FROM citations_edges ORDER BY citing, cited"
            ).fetchall()
        return [(row["citing"], row["cited"]) for row in rows]

    def snapshots(self) -> dict[str, list[tuple[date, int]]]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT openalex_id, day, count FROM citations_snapshots ORDER BY day"
            ).fetchall()
        found: dict[str, list[tuple[date, int]]] = {}
        for row in rows:
            found.setdefault(row["openalex_id"], []).append(
                (date.fromisoformat(row["day"]), row["count"])
            )
        return found

    def checked_since(self, limit: datetime) -> set[str]:
        with self.database.read() as connection:
            rows = connection.execute("SELECT key, checked_at FROM citations_lookups").fetchall()
        return {row["key"] for row in rows if datetime.fromisoformat(row["checked_at"]) > limit}

    def mark_checked(self, keys: Sequence[str], now: datetime) -> None:
        with self.database.transaction() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO citations_lookups VALUES (?, ?)",
                [(key, now.isoformat()) for key in keys],
            )

    def save_references(
        self, citing: str, targets: Sequence[str], contexts: Sequence[CitationContext]
    ) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "DELETE FROM citations_edges WHERE citing = ? AND origin = 'pdf'", (citing,)
            )
            connection.executemany(
                "INSERT OR IGNORE INTO citations_edges VALUES (?, ?, 'pdf')",
                [(citing, target) for target in targets],
            )
            connection.execute("DELETE FROM citations_contexts WHERE citing = ?", (citing,))
            connection.executemany(
                "INSERT INTO citations_contexts VALUES (?, ?, ?, ?)",
                [(citing, c.cited, n, c.model_dump_json()) for n, c in enumerate(contexts)],
            )

    def contexts(self, cited: str, citing: str | None = None) -> list[CitationContext]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT record FROM citations_contexts WHERE cited = ? AND (? IS NULL OR "
                "citing = ?) ORDER BY citing, position",
                (cited, citing, citing),
            ).fetchall()
        return [CitationContext.model_validate_json(row["record"]) for row in rows]
