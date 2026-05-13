"""
SQLite-backed chat history for Orion GPT.

Stores session metadata (title, timestamps) and per-session messages.
Used by the API to power the sidebar (list chats) and chat reload features.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "chat_history.db"


@dataclass
class SessionInfo:
    session_id: str
    title: str
    created_at: float
    updated_at: float


@dataclass
class Message:
    role: str
    content: str
    timestamp: float


class HistoryStore:
    """SQLite-backed persistent chat history."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = db_path or _DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                        ON DELETE CASCADE
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, timestamp)
            """)

    def create_session(self, session_id: str, title: str = "New Chat") -> None:
        now = time.time()
        with self._get_conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )

    def update_title(self, session_id: str, title: str) -> None:
        with self._get_conn() as conn:
            conn.execute(
                "UPDATE sessions SET title = ? WHERE session_id = ?",
                (title, session_id),
            )

    def add_message(self, session_id: str, role: str, content: str) -> None:
        now = time.time()
        with self._get_conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (session_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, "New Chat", now, now),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

    def auto_title(self, session_id: str) -> str:
        """Generate a title from the first user message (truncated to 50 chars)."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT content FROM messages WHERE session_id = ? AND role = 'user' "
                "ORDER BY timestamp LIMIT 1",
                (session_id,),
            ).fetchone()
        if row:
            title = row[0][:50].strip()
            if len(row[0]) > 50:
                title += "..."
            self.update_title(session_id, title)
            return title
        return "New Chat"

    def list_sessions(self) -> list[SessionInfo]:
        """Return all sessions, most recently updated first."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT session_id, title, created_at, updated_at "
                "FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [
            SessionInfo(session_id=r[0], title=r[1], created_at=r[2], updated_at=r[3])
            for r in rows
        ]

    def get_messages(self, session_id: str) -> list[Message]:
        """Return all messages for a session in chronological order."""
        with self._get_conn() as conn:
            rows = conn.execute(
                "SELECT role, content, timestamp FROM messages "
                "WHERE session_id = ? ORDER BY timestamp",
                (session_id,),
            ).fetchall()
        return [Message(role=r[0], content=r[1], timestamp=r[2]) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self._get_conn() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def session_exists(self, session_id: str) -> bool:
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return row is not None