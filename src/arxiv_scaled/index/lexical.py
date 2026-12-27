import re
from collections.abc import Sequence

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import Chunk, SearchFilter, SearchHit, StageScores
from arxiv_scaled.index.base import group_ids
from arxiv_scaled.index.filters import sql_row, to_sql

_MAX_TERMS = 64


# Each word becomes a quoted FTS5 string, so user text cannot act as query syntax.
def match_expression(query: str) -> str:
    words = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))[:_MAX_TERMS]
    return " OR ".join(f'"{word}"' for word in words)


class Fts5Index:
    def __init__(
        self, database: Database, weights: tuple[float, float, float] = (8.0, 3.0, 1.0)
    ) -> None:
        self._database = database
        # Title, abstract, body.
        self._weights = weights
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS lexical_chunks ("
                "id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, ordinal INTEGER NOT NULL, "
                "arxiv_id TEXT NOT NULL, categories TEXT NOT NULL, labels TEXT NOT NULL, "
                "authors TEXT NOT NULL, section TEXT NOT NULL, published REAL NOT NULL, "
                "payload TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS lexical_chunks_paper ON lexical_chunks (arxiv_id)"
            )
            connection.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS lexical_fts USING fts5("
                "title, abstract, body, tokenize='porter unicode61 remove_diacritics 2')"
            )

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        with self._database.transaction() as connection:
            for chunk in chunks:
                for row in connection.execute(
                    "SELECT id FROM lexical_chunks WHERE chunk_id = ?", (chunk.chunk_id,)
                ).fetchall():
                    connection.execute("DELETE FROM lexical_fts WHERE rowid = ?", (row[0],))
                    connection.execute("DELETE FROM lexical_chunks WHERE id = ?", (row[0],))
                rowid = connection.execute(
                    "INSERT INTO lexical_chunks VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (chunk.chunk_id, chunk.ordinal, *sql_row(chunk), chunk.model_dump_json()),
                ).lastrowid
                abstract = chunk.section.strip().casefold() == "abstract"
                connection.execute(
                    "INSERT INTO lexical_fts (rowid, title, abstract, body) VALUES (?, ?, ?, ?)",
                    (
                        rowid,
                        chunk.metadata.title,
                        chunk.text if abstract else "",
                        "" if abstract else chunk.text,
                    ),
                )

    def delete_paper(self, arxiv_id: str) -> int:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM lexical_fts WHERE rowid IN "
                "(SELECT id FROM lexical_chunks WHERE arxiv_id = ?)",
                (arxiv_id,),
            )
            return connection.execute(
                "DELETE FROM lexical_chunks WHERE arxiv_id = ?", (arxiv_id,)
            ).rowcount

    def search(self, query: str, top_k: int, filter: SearchFilter) -> list[SearchHit]:
        expression = match_expression(query)
        if not expression:
            return []
        where, params = to_sql(filter)
        sql = (
            "SELECT c.payload, -bm25(lexical_fts, ?, ?, ?) AS score "  # noqa: S608
            "FROM lexical_fts JOIN lexical_chunks c ON c.id = lexical_fts.rowid "
            f"WHERE lexical_fts MATCH ? AND {where} ORDER BY score DESC, c.chunk_id LIMIT ?"
        )
        with self._database.read() as connection:
            rows = connection.execute(sql, (*self._weights, expression, *params, top_k)).fetchall()
        return [
            SearchHit(
                chunk=Chunk.model_validate_json(row[0]),
                score=row[1],
                scores=StageScores(lexical=row[1]),
            )
            for row in rows
        ]

    def paper_chunks(self, arxiv_id: str) -> list[Chunk]:
        with self._database.read() as connection:
            rows = connection.execute(
                "SELECT payload FROM lexical_chunks WHERE arxiv_id = ? ORDER BY ordinal",
                (arxiv_id,),
            ).fetchall()
        return [Chunk.model_validate_json(row[0]) for row in rows]

    def chunk_ids(self) -> dict[str, set[str]]:
        with self._database.read() as connection:
            rows = connection.execute("SELECT arxiv_id, chunk_id FROM lexical_chunks").fetchall()
        return group_ids([(row[0], row[1]) for row in rows])

    def count(self) -> int:
        with self._database.read() as connection:
            return int(connection.execute("SELECT count(*) FROM lexical_chunks").fetchone()[0])


def build(container: Container) -> Fts5Index:
    settings = container.settings.retrieval
    weights = (settings.title_weight, settings.abstract_weight, settings.body_weight)
    return Fts5Index(container.database(), weights)
