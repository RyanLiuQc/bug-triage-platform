"""SQLite persistence store for triaged incidents, briefs, and evidence chunks."""

from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3

from pydantic import TypeAdapter

from triage.graph.models import BugReport, RootCauseBrief
from triage.rag.models import CodeChunk

_CHUNKS_ADAPTER = TypeAdapter(list[CodeChunk])


class IncidentStore:
    """Lightweight SQLite store shared between Batch Triage (M3) and Live Copilot (M4)."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    bug_json TEXT NOT NULL,
                    brief_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(
        self,
        bug: BugReport,
        brief: RootCauseBrief,
        evidence_chunks: list[CodeChunk],
    ) -> None:
        """Upsert a triaged incident and its pruned code evidence."""
        evidence_json = json.dumps([c.model_dump() for c in evidence_chunks])
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO incidents (incident_id, bug_json, brief_json, evidence_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(incident_id) DO UPDATE SET
                    bug_json = excluded.bug_json,
                    brief_json = excluded.brief_json,
                    evidence_json = excluded.evidence_json,
                    created_at = excluded.created_at
                """,
                (
                    bug.incident_id,
                    bug.model_dump_json(),
                    brief.model_dump_json(),
                    evidence_json,
                    created_at,
                ),
            )

    def get(
        self,
        incident_id: str,
    ) -> tuple[BugReport, RootCauseBrief, list[CodeChunk]] | None:
        """Fetch a saved incident by ID, or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT bug_json, brief_json, evidence_json FROM incidents WHERE incident_id = ?",
                (incident_id,),
            ).fetchone()
        if row is None:
            return None
        bug = BugReport.model_validate_json(row[0])
        brief = RootCauseBrief.model_validate_json(row[1])
        evidence = _CHUNKS_ADAPTER.validate_json(row[2])
        return bug, brief, evidence

    def list_ids(self) -> list[str]:
        """Return all persisted incident IDs ordered by creation time."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT incident_id FROM incidents ORDER BY created_at ASC"
            ).fetchall()
        return [str(r[0]) for r in rows]
