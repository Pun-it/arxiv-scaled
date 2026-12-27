from datetime import datetime
from typing import TYPE_CHECKING

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import Turn

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


class SqliteMemory:
    def __init__(self, database: Database) -> None:
        self._database = database
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS memory_turns (id INTEGER PRIMARY KEY, "
                "session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, "
                "created_at TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS memory_turns_session ON memory_turns (session_id, id)"
            )

    def append(self, turn: Turn) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "INSERT INTO memory_turns (session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (turn.session_id, turn.role, turn.content, turn.created_at.isoformat()),
            )

    def history(self, session_id: str, limit: int = 10) -> list[Turn]:
        with self._database.read() as connection:
            rows = connection.execute(
                "SELECT session_id, role, content, created_at FROM memory_turns "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, max(limit, 0)),
            ).fetchall()
        return [
            Turn(
                session_id=row["session_id"],
                role=row["role"],
                content=row["content"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in reversed(rows)
        ]

    # Most recently used first.
    def sessions(self) -> list[str]:
        with self._database.read() as connection:
            rows = connection.execute(
                "SELECT session_id FROM memory_turns GROUP BY session_id ORDER BY MAX(id) DESC"
            ).fetchall()
        return [row["session_id"] for row in rows]

    def clear(self, session_id: str) -> int:
        with self._database.transaction() as connection:
            return connection.execute(
                "DELETE FROM memory_turns WHERE session_id = ?", (session_id,)
            ).rowcount


def build(container: "Container") -> SqliteMemory:
    return SqliteMemory(container.database())
