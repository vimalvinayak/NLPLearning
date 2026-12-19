"""Storage layer: save classified emails in SQLite and record user feedback (release / report spam)."""
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import config

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS emails (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    text             TEXT NOT NULL,
    label            TEXT NOT NULL,
    spam_probability REAL,
    action           TEXT NOT NULL,
    reason           TEXT,
    status           TEXT NOT NULL,
    user_label       TEXT,
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


class EmailStore:
    """One SQLite file. Every method opens a short connection, does one job, and closes it."""

    def __init__(self, db_path: Path = config.DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(CREATE_TABLE)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Open -> hand over -> commit -> ALWAYS close (even on errors)."""
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row  # rows behave like dicts: row["text"]
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def add(self, text: str, prediction: dict) -> int:
        """Save a classified email on the shelf the model chose. Returns its new id."""
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO emails (text, label, spam_probability, action, reason, status) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (text, prediction["label"], prediction["spam_probability"],
                 prediction["action"], prediction["reason"], prediction["action"]),
            )
            return cursor.lastrowid

    def get(self, email_id: int) -> dict | None:
        """One email by id, or None if it does not exist."""
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM emails WHERE id = ?", (email_id,)).fetchone()
        return dict(row) if row else None

    def list_by_status(self, status: str) -> list[dict]:
        """All emails on one shelf (inbox / review / quarantine), newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM emails WHERE status = ? ORDER BY id DESC", (status,)
            ).fetchall()
        return [dict(row) for row in rows]

    def release(self, email_id: int) -> bool:
        """User says 'not spam': move to inbox and record the human label 'ham'."""
        return self._set_status(email_id, status="inbox", user_label="ham")

    def report_spam(self, email_id: int) -> bool:
        """User says 'this is spam': move to quarantine and record the human label 'spam'."""
        return self._set_status(email_id, status="quarantine", user_label="spam")

    def feedback(self) -> list[dict]:
        """Human-corrected emails = new training data for the next retrain."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT text, user_label FROM emails WHERE user_label IS NOT NULL ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict:
        """Emails per shelf + how many the user corrected (for the Overview tab)."""
        with self._connect() as connection:
            rows = connection.execute("SELECT status, COUNT(*) AS total FROM emails GROUP BY status").fetchall()
            corrections = connection.execute(
                "SELECT COUNT(*) FROM emails WHERE user_label IS NOT NULL"
            ).fetchone()[0]
        shelves = {"inbox": 0, "review": 0, "quarantine": 0} | {row["status"]: row["total"] for row in rows}
        return {**shelves, "corrections": corrections}
    
    def _set_status(self, email_id: int, status: str, user_label: str) -> bool:
        """Move an email to another shelf. False = no email with that id (the API will return 404)."""
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE emails SET status = ?, user_label = ? WHERE id = ?",
                (status, user_label, email_id),
            )
            return cursor.rowcount == 1