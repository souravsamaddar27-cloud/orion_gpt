"""
SQLite-backed memory stores: episodic, semantic, procedural.

All three share the same row schema and base CRUD machinery; only the
default tier value differs. We keep them in one module so the schema and
migrations live in exactly one place.

The store does NOT index embeddings yet; retrieval falls back to lexical
similarity (Jaccard on tokens). Phase 5 wires in a real vector index
(FAISS or sqlite-vss). The MemoryQuery contract is stable, so retrieval
backends can swap underneath without touching callers.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable

from config import settings
from core.contracts import MemoryHit, MemoryItem, MemoryQuery, MemoryType
from core.memory.base import MemoryStore
from core.memory.salience import score as salience_score


_DEFAULT_DB = Path(settings.DATA_DIR) / "memory.db"


# ---------------------------------------------------------------------------
# Shared SQLite plumbing
# ---------------------------------------------------------------------------

class _SqliteMemoryStore(MemoryStore):
    """Common base for all SQLite-backed tiers."""

    tier: MemoryType = MemoryType.EPISODIC  # subclasses override

    def __init__(self, db_path: Path | None = None) -> None:
        self._db_path = Path(db_path) if db_path else _DEFAULT_DB
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    payload TEXT NOT NULL DEFAULT '{}',
                    importance REAL NOT NULL DEFAULT 0,
                    emotional_weight REAL NOT NULL DEFAULT 0,
                    recurrence INTEGER NOT NULL DEFAULT 0,
                    future_relevance REAL NOT NULL DEFAULT 0,
                    retrieval_count INTEGER NOT NULL DEFAULT 0,
                    session_id TEXT,
                    topic TEXT,
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_accessed_at REAL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    deleted INTEGER NOT NULL DEFAULT 0
                )
            """)
            c.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_type_session
                ON memory_items(type, session_id, deleted)
            """)
            c.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_topic
                ON memory_items(topic, deleted)
            """)

    # ---- (de)serialisation -------------------------------------------------

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            type=MemoryType(row["type"]),
            content=row["content"],
            payload=json.loads(row["payload"]) if row["payload"] else {},
            importance=row["importance"],
            emotional_weight=row["emotional_weight"],
            recurrence=row["recurrence"],
            future_relevance=row["future_relevance"],
            retrieval_count=row["retrieval_count"],
            session_id=row["session_id"],
            topic=row["topic"],
            tags=tuple(json.loads(row["tags"])) if row["tags"] else (),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_accessed_at=row["last_accessed_at"],
            pinned=bool(row["pinned"]),
            deleted=bool(row["deleted"]),
        )

    # ---- write path -------------------------------------------------------

    def add(self, item: MemoryItem) -> MemoryItem:
        item.type = self.tier
        item.updated_at = time.time()
        with self._conn() as c:
            c.execute(
                """
                INSERT INTO memory_items
                    (id, type, content, payload, importance, emotional_weight,
                     recurrence, future_relevance, retrieval_count, session_id,
                     topic, tags, created_at, updated_at, last_accessed_at,
                     pinned, deleted)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    content=excluded.content,
                    payload=excluded.payload,
                    importance=excluded.importance,
                    emotional_weight=excluded.emotional_weight,
                    recurrence=excluded.recurrence,
                    future_relevance=excluded.future_relevance,
                    retrieval_count=excluded.retrieval_count,
                    session_id=excluded.session_id,
                    topic=excluded.topic,
                    tags=excluded.tags,
                    updated_at=excluded.updated_at,
                    last_accessed_at=excluded.last_accessed_at,
                    pinned=excluded.pinned,
                    deleted=excluded.deleted
                """,
                (
                    item.id, item.type.value, item.content,
                    json.dumps(item.payload, ensure_ascii=False),
                    item.importance, item.emotional_weight, item.recurrence,
                    item.future_relevance, item.retrieval_count,
                    item.session_id, item.topic,
                    json.dumps(list(item.tags)),
                    item.created_at, item.updated_at, item.last_accessed_at,
                    int(item.pinned), int(item.deleted),
                ),
            )
        return item

    def delete(self, item_id: str, *, hard: bool = False) -> bool:
        with self._conn() as c:
            if hard:
                cur = c.execute("DELETE FROM memory_items WHERE id = ?", (item_id,))
            else:
                cur = c.execute(
                    "UPDATE memory_items SET deleted=1, updated_at=? WHERE id=?",
                    (time.time(), item_id),
                )
            return cur.rowcount > 0

    # ---- read path --------------------------------------------------------

    def get(self, item_id: str) -> MemoryItem | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM memory_items WHERE id = ?", (item_id,)
            ).fetchone()
        return self._row_to_item(row) if row else None

    def all(self, *, include_deleted: bool = False) -> list[MemoryItem]:
        sql = "SELECT * FROM memory_items WHERE type = ?"
        args: list = [self.tier.value]
        if not include_deleted:
            sql += " AND deleted = 0"
        sql += " ORDER BY updated_at DESC"
        with self._conn() as c:
            rows = c.execute(sql, args).fetchall()
        return [self._row_to_item(r) for r in rows]

    def search(self, query: MemoryQuery) -> list[MemoryHit]:
        sql = "SELECT * FROM memory_items WHERE type = ? AND deleted = 0"
        args: list = [self.tier.value]
        if query.session_id and self.tier is MemoryType.EPISODIC:
            sql += " AND (session_id = ? OR session_id IS NULL)"
            args.append(query.session_id)
        if query.topic:
            sql += " AND (topic = ? OR topic IS NULL)"
            args.append(query.topic)

        with self._conn() as c:
            rows = c.execute(sql, args).fetchall()

        text_lower = query.text.lower().strip()
        hits: list[MemoryHit] = []
        for row in rows:
            it = self._row_to_item(row)
            sal = salience_score(it)
            if sal < query.min_salience:
                continue
            sim = _overlap(text_lower, it.content.lower()) if text_lower else 0.0
            score = 0.55 * sim + 0.45 * sal
            hits.append(MemoryHit(item=it, score=score, similarity=sim))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: query.top_k]


def _overlap(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ---------------------------------------------------------------------------
# Concrete tiers
# ---------------------------------------------------------------------------

class EpisodicMemoryStore(_SqliteMemoryStore):
    """Time-ordered events / interactions per session."""
    tier = MemoryType.EPISODIC


class SemanticMemoryStore(_SqliteMemoryStore):
    """Stable facts (user / project / domain). Session-agnostic."""
    tier = MemoryType.SEMANTIC


class ProceduralMemoryStore(_SqliteMemoryStore):
    """Behavioural preferences / interaction style."""
    tier = MemoryType.PROCEDURAL
