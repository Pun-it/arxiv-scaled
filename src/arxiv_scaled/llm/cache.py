from typing import TYPE_CHECKING

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.ports import Clock

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


class SqliteCache:
    def __init__(self, database: Database, clock: Clock) -> None:
        self._database = database
        self._clock = clock
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS cache_entries "
                "(key TEXT PRIMARY KEY, value TEXT NOT NULL, expires_at REAL)"
            )

    def get(self, key: str) -> str | None:
        now = self._clock.now().timestamp()
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT value FROM cache_entries "
                "WHERE key = ? AND (expires_at IS NULL OR expires_at > ?)",
                (key, now),
            ).fetchone()
        return None if row is None else str(row["value"])

    def set(self, key: str, value: str, ttl_seconds: float | None = None) -> None:
        expires = None if ttl_seconds is None else self._clock.now().timestamp() + ttl_seconds
        with self._database.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO cache_entries VALUES (?, ?, ?)", (key, value, expires)
            )

    def clear(self) -> int:
        with self._database.transaction() as connection:
            return connection.execute("DELETE FROM cache_entries").rowcount


def build(container: "Container") -> SqliteCache:
    return SqliteCache(container.database(), container.clock())
