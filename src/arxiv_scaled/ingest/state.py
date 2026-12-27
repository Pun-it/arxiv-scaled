from datetime import UTC, datetime
from typing import TYPE_CHECKING

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import IngestReport, PaperRecord, PaperStatus, SearchFilter

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS state_papers (arxiv_id TEXT PRIMARY KEY, status TEXT NOT NULL,"
    " published TEXT NOT NULL, degraded INTEGER NOT NULL, record TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS state_papers_published ON state_papers (published)",
    "CREATE TABLE IF NOT EXISTS state_watermarks (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS state_runs (run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL,"
    " report TEXT NOT NULL)",
)


def _stamp(value: datetime) -> str:
    # One time zone and one width, so text order is time order.
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _matches(filter: SearchFilter, record: PaperRecord) -> bool:
    paper = record.paper
    return filter.matches(
        arxiv_id=paper.arxiv_id,
        categories=paper.categories,
        labels=tuple(c.label for c in record.classifications),
        authors=paper.authors,
        published=paper.published,
    )


class SqliteStateStore:
    def __init__(self, database: Database) -> None:
        self.database = database
        with database.transaction() as connection:
            for statement in _SCHEMA:
                connection.execute(statement)

    def get(self, arxiv_id: str) -> PaperRecord | None:
        with self.database.read() as connection:
            row = connection.execute(
                "SELECT record FROM state_papers WHERE arxiv_id = ?", (arxiv_id,)
            ).fetchone()
        return PaperRecord.model_validate_json(row["record"]) if row else None

    def save(self, record: PaperRecord) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO state_papers VALUES (?, ?, ?, ?, ?)",
                (
                    record.paper.arxiv_id,
                    record.status.value,
                    _stamp(record.paper.published),
                    record.status is PaperStatus.INDEXED and record.error is not None,
                    record.model_dump_json(),
                ),
            )

    def delete(self, arxiv_id: str) -> bool:
        with self.database.transaction() as connection:
            cursor = connection.execute("DELETE FROM state_papers WHERE arxiv_id = ?", (arxiv_id,))
        return cursor.rowcount > 0

    def _matching(self, filter: SearchFilter) -> list[PaperRecord]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT record FROM state_papers ORDER BY published DESC, arxiv_id DESC"
            ).fetchall()
        records = (PaperRecord.model_validate_json(row["record"]) for row in rows)
        return [r for r in records if _matches(filter, r)]

    def list_papers(
        self,
        filter: SearchFilter = SearchFilter(),
        limit: int | None = 50,
        offset: int = 0,
    ) -> list[PaperRecord]:
        records = self._matching(filter)
        return records[offset : None if limit is None else offset + limit]

    def list_failed(self) -> list[PaperRecord]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT record FROM state_papers WHERE status = ? OR degraded"
                " ORDER BY published, arxiv_id",
                (PaperStatus.FAILED.value,),
            ).fetchall()
        return [PaperRecord.model_validate_json(row["record"]) for row in rows]

    def count_papers(self, filter: SearchFilter = SearchFilter()) -> int:
        return len(self._matching(filter))

    def count_by_category(self, filter: SearchFilter = SearchFilter()) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._matching(filter):
            category = record.paper.primary_category
            counts[category] = counts.get(category, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    def get_watermark(self, key: str) -> datetime | None:
        with self.database.read() as connection:
            row = connection.execute(
                "SELECT value FROM state_watermarks WHERE key = ?", (key,)
            ).fetchone()
        return datetime.fromisoformat(row["value"]) if row else None

    def set_watermark(self, key: str, value: datetime) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO state_watermarks VALUES (?, ?)", (key, _stamp(value))
            )

    def save_run(self, report: IngestReport) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO state_runs VALUES (?, ?, ?)",
                (report.run_id, _stamp(report.started_at), report.model_dump_json()),
            )

    def list_runs(self, limit: int = 20) -> list[IngestReport]:
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT report FROM state_runs ORDER BY started_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [IngestReport.model_validate_json(row["report"]) for row in rows]


def build_state_store(container: "Container") -> SqliteStateStore:
    return SqliteStateStore(container.database())
