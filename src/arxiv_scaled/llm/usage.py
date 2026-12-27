from datetime import UTC, datetime
from typing import TYPE_CHECKING

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import UsageRecord, UsageSummary

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


def _stamp(value: datetime) -> str:
    # One zone and one width, so that text order is time order.
    return value.astimezone(UTC).isoformat(timespec="microseconds")


class SqliteUsageLedger:
    def __init__(self, database: Database) -> None:
        self._database = database
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS usage_records ("
                "at TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, "
                "task TEXT NOT NULL, input_tokens INTEGER NOT NULL, "
                "output_tokens INTEGER NOT NULL, cost_usd REAL, cached INTEGER NOT NULL)"
            )

    def record(self, record: UsageRecord) -> None:
        usage = record.usage
        with self._database.transaction() as connection:
            connection.execute(
                "INSERT INTO usage_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _stamp(record.at),
                    record.provider,
                    record.model,
                    record.task.value,
                    usage.input_tokens,
                    usage.output_tokens,
                    # NULL is an unknown cost. It is not zero.
                    usage.cost_usd if usage.cost_known else None,
                    usage.cached,
                ),
            )

    def summary(self, since: datetime | None = None) -> UsageSummary:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS calls, COALESCE(SUM(cached), 0) AS cached_calls, "
                "COALESCE(SUM(input_tokens), 0) AS input_tokens, "
                "COALESCE(SUM(output_tokens), 0) AS output_tokens, "
                "COALESCE(SUM(cost_usd), 0.0) AS cost_usd, "
                "COALESCE(SUM(cost_usd IS NULL), 0) AS unpriced_calls "
                "FROM usage_records WHERE at >= ?",
                ("" if since is None else _stamp(since),),
            ).fetchone()
        return UsageSummary(**dict(row))


def build(container: "Container") -> SqliteUsageLedger:
    return SqliteUsageLedger(container.database())
