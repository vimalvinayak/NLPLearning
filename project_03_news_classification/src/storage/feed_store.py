"""Storage layer: one SQLite table holds every story, its feed and who decided it."""
import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import config

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS articles (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    text           TEXT NOT NULL UNIQUE,
    model_category TEXT NOT NULL,
    confidence     REAL NOT NULL,
    top_categories TEXT NOT NULL,
    feed           TEXT,
    decided_by     TEXT,
    created_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""
CREATE_INDEX = "CREATE INDEX IF NOT EXISTS idx_articles_feed ON articles (feed)"
FEEDS = [*config.CATEGORIES, config.REJECTED_FEED]


def _to_dict(row: sqlite3.Row) -> dict:
    """Database row -> normal dict, with the saved JSON text turned back into a list."""
    return {**dict(row), "top_categories": json.loads(row["top_categories"])}


class FeedStore:
    """One SQLite file. feed = NULL means the story is waiting for the editor."""

    def __init__(self, db_path: Path = config.DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(CREATE_TABLE)
            connection.execute(CREATE_INDEX)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Open -> hand over -> commit -> ALWAYS close (even on errors)."""
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def add(self, text: str, prediction: dict) -> int:
        """Save a story once and return its id. The same story again returns the old id."""
        text = " ".join(text.split())  # extra spaces must not hide a duplicate
        published = prediction["action"] == "publish"
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO articles (text, model_category, confidence, top_categories, feed, decided_by) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(text) DO NOTHING",
                (text, prediction["category"], prediction["confidence"],
                 json.dumps(prediction["top_categories"]),
                 prediction["category"] if published else None,
                 "model" if published else None),
            )
            return connection.execute("SELECT id FROM articles WHERE text = ?", (text,)).fetchone()["id"]

    def get(self, article_id: int) -> dict | None:
        """One story by id, or None if it does not exist."""
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()
        return _to_dict(row) if row else None

    def list_feed(self, feed: str, limit: int = 50) -> list[dict]:
        """Stories in one feed, newest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM articles WHERE feed = ? ORDER BY id DESC LIMIT ?", (feed, limit)
            ).fetchall()
        return [_to_dict(row) for row in rows]

    def review_queue(self, limit: int = 50) -> list[dict]:
        """Stories waiting for the editor, oldest first."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM articles WHERE feed IS NULL ORDER BY id LIMIT ?", (limit,)
            ).fetchall()
        return [_to_dict(row) for row in rows]

    def assign(self, article_id: int, feed: str) -> bool:
        """The editor chooses the feed. False = no story with that id."""
        if feed not in FEEDS:
            raise ValueError(f"Unknown feed: {feed}")
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE articles SET feed = ?, decided_by = 'editor' WHERE id = ?", (feed, article_id)
            )
            return cursor.rowcount == 1

    def editor_labels(self) -> list[dict]:
        """Stories labelled by a human = new training data for the next retrain."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT text, model_category, feed FROM articles WHERE decided_by = 'editor' ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        """Stories per feed, plus how many wait for review."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT COALESCE(feed, 'review') AS name, COUNT(*) AS total FROM articles GROUP BY name"
            ).fetchall()
        return dict.fromkeys([*FEEDS, "review"], 0) | {row["name"]: row["total"] for row in rows}