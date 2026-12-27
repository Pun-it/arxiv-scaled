"""SQLite tables for profiles, procedures, and one record for each question."""

import hashlib
import json
from datetime import datetime
from importlib.resources import files

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.models import EscalationSummary, ModelProfile, Procedure


class BoostStore:
    def __init__(self, database: Database) -> None:
        self._database = database
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS boost_profiles (model TEXT, digest TEXT,"
                " profile TEXT NOT NULL, PRIMARY KEY (model, digest))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS boost_procedures (id TEXT PRIMARY KEY,"
                " name TEXT NOT NULL, applies_when TEXT NOT NULL, steps TEXT NOT NULL,"
                " source TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS boost_questions (at TEXT NOT NULL,"
                " escalated INTEGER NOT NULL, accepted INTEGER NOT NULL,"
                " cost_usd REAL NOT NULL, cost_known INTEGER NOT NULL)"
            )
        shipped = files("arxiv_scaled.boost").joinpath("procedures.json")
        for item in json.loads(shipped.read_text(encoding="utf-8")):
            self.add_procedure(**item, source="shipped")

    def profile(self, model: str, digest: str) -> ModelProfile | None:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT profile FROM boost_profiles WHERE model = ? AND digest = ?", (model, digest)
            ).fetchone()
        return ModelProfile.model_validate_json(row["profile"]) if row else None

    def save_profile(self, profile: ModelProfile) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO boost_profiles VALUES (?, ?, ?)",
                (profile.model, profile.digest, profile.model_dump_json()),
            )

    def add_procedure(self, name: str, applies_when: str, steps: str, source: str) -> Procedure:
        identity = hashlib.sha256(f"{name}\n{applies_when}\n{steps}".encode()).hexdigest()[:12]
        procedure = Procedure(
            procedure_id=identity,
            name=name,
            applies_when=applies_when,
            steps=steps,
            source=source,
        )
        with self._database.transaction() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO boost_procedures VALUES (?, ?, ?, ?, ?)",
                (identity, name, applies_when, steps, source),
            )
        return procedure

    def procedures(self) -> list[Procedure]:
        with self._database.read() as connection:
            rows = connection.execute("SELECT * FROM boost_procedures ORDER BY name").fetchall()
        return [
            Procedure(
                procedure_id=row["id"],
                name=row["name"],
                applies_when=row["applies_when"],
                steps=row["steps"],
                source=row["source"],
            )
            for row in rows
        ]

    def approve_procedure(self, procedure_id: str) -> bool:
        with self._database.transaction() as connection:
            cursor = connection.execute(
                "UPDATE boost_procedures SET source = 'user' WHERE id = ? AND source = 'checked'",
                (procedure_id,),
            )
        return cursor.rowcount > 0

    # A removed shipped procedure comes back at the next start.
    def remove_procedure(self, procedure_id: str) -> bool:
        with self._database.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM boost_procedures WHERE id = ?", (procedure_id,)
            )
        return cursor.rowcount > 0

    def record_question(
        self, at: datetime, escalated: bool, accepted: bool, cost_usd: float, cost_known: bool
    ) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "INSERT INTO boost_questions VALUES (?, ?, ?, ?, ?)",
                (at.isoformat(), escalated, accepted, cost_usd, cost_known),
            )

    def escalations(self) -> EscalationSummary:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(escalated), 0), COALESCE(SUM(accepted), 0),"
                " COALESCE(SUM(cost_usd), 0), COALESCE(SUM(NOT cost_known), 0)"
                " FROM boost_questions"
            ).fetchone()
        return EscalationSummary(
            questions=row[0],
            escalations=row[1],
            accepted=row[2],
            cost_usd=row[3],
            unpriced_calls=row[4],
        )
