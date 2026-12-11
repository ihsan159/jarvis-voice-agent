"""SQLite long-term memory: conversation transcripts and remembered facts."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id),
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Fact:
    id: int
    text: str
    created_at: str


class MemoryStore:
    def __init__(self, db_path: str | Path = ":memory:"):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------ conversations
    def new_conversation(self) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO conversations (started_at) VALUES (?)", (_now(),)
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def add_message(self, conversation_id: int, role: str, content: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
                (conversation_id, role, content, _now()),
            )
            self._conn.commit()

    def recent_messages(self, limit: int = 20, exclude_conversation: int | None = None) -> list[dict]:
        """Most recent messages (oldest first), optionally skipping one conversation."""
        sql = "SELECT role, content, created_at FROM messages"
        params: tuple = ()
        if exclude_conversation is not None:
            sql += " WHERE conversation_id != ?"
            params = (exclude_conversation,)
        sql += " ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, (*params, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def search_messages(self, query: str, limit: int = 10) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, created_at FROM messages WHERE content LIKE ? "
                "ORDER BY id DESC LIMIT ?",
                (f"%{query}%", limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ facts
    def add_fact(self, text: str) -> int:
        text = text.strip()
        if not text:
            raise ValueError("fact text is empty")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO facts (text, created_at) VALUES (?, ?)", (text, _now())
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_facts(self) -> list[Fact]:
        with self._lock:
            rows = self._conn.execute("SELECT id, text, created_at FROM facts ORDER BY id").fetchall()
        return [Fact(**dict(r)) for r in rows]

    def search_facts(self, query: str) -> list[Fact]:
        words = [w for w in query.lower().split() if len(w) > 2] or [query.lower()]
        clause = " OR ".join("LOWER(text) LIKE ?" for _ in words)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, text, created_at FROM facts WHERE {clause} ORDER BY id",
                tuple(f"%{w}%" for w in words),
            ).fetchall()
        return [Fact(**dict(r)) for r in rows]

    def delete_fact(self, fact_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            self._conn.commit()
            return cur.rowcount > 0
