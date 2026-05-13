"""
Session memory — in-process, short-lived, per-session.

Stores the most recent N items keyed by session id. Cleared on RESET.
No persistence; fast O(1) append. Suitable for active conversation context.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Iterable

from config import settings
from core.contracts import MemoryHit, MemoryItem, MemoryQuery, MemoryType
from core.memory.base import MemoryStore
from core.memory.salience import score as salience_score


class SessionMemoryStore(MemoryStore):
    """Per-session ring of MemoryItems."""

    tier = MemoryType.SESSION

    def __init__(self, max_items_per_session: int | None = None) -> None:
        # Insertion-ordered dict so we can evict the oldest cheaply.
        self._by_session: dict[str, OrderedDict[str, MemoryItem]] = {}
        self._max = max_items_per_session or getattr(
            settings, "SESSION_MEMORY_MAX_ITEMS", 50
        )

    # ---- helpers ----------------------------------------------------------

    def _bucket(self, session_id: str | None) -> OrderedDict[str, MemoryItem]:
        key = session_id or "__global__"
        if key not in self._by_session:
            self._by_session[key] = OrderedDict()
        return self._by_session[key]

    def _evict(self, bucket: OrderedDict[str, MemoryItem]) -> None:
        while len(bucket) > self._max:
            bucket.popitem(last=False)

    # ---- write path -------------------------------------------------------

    def add(self, item: MemoryItem) -> MemoryItem:
        item.type = MemoryType.SESSION
        item.updated_at = time.time()
        bucket = self._bucket(item.session_id)
        # If replacing, drop then re-append to refresh recency.
        bucket.pop(item.id, None)
        bucket[item.id] = item
        self._evict(bucket)
        return item

    def delete(self, item_id: str, *, hard: bool = False) -> bool:
        for bucket in self._by_session.values():
            it = bucket.get(item_id)
            if it is None:
                continue
            if hard:
                bucket.pop(item_id, None)
            else:
                it.deleted = True
                it.updated_at = time.time()
            return True
        return False

    # ---- read path --------------------------------------------------------

    def get(self, item_id: str) -> MemoryItem | None:
        for bucket in self._by_session.values():
            it = bucket.get(item_id)
            if it is not None:
                return it
        return None

    def all(self, *, include_deleted: bool = False) -> list[MemoryItem]:
        out: list[MemoryItem] = []
        for bucket in self._by_session.values():
            for it in bucket.values():
                if it.deleted and not include_deleted:
                    continue
                out.append(it)
        return out

    def search(self, query: MemoryQuery) -> list[MemoryHit]:
        bucket: Iterable[MemoryItem]
        if query.session_id:
            bucket = self._bucket(query.session_id).values()
        else:
            bucket = (it for b in self._by_session.values() for it in b.values())

        text_lower = query.text.lower().strip()
        hits: list[MemoryHit] = []
        for it in bucket:
            if it.deleted:
                continue
            if query.topic and (it.topic or "").lower() != query.topic.lower():
                continue
            sal = salience_score(it)
            if sal < query.min_salience:
                continue
            # Cheap lexical overlap as similarity — session memory is small.
            sim = _overlap(text_lower, it.content.lower()) if text_lower else 0.0
            score = 0.6 * sim + 0.4 * sal
            hits.append(MemoryHit(item=it, score=score, similarity=sim))

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: query.top_k]

    # ---- session helpers --------------------------------------------------

    def clear_session(self, session_id: str) -> None:
        self._by_session.pop(session_id, None)


def _overlap(a: str, b: str) -> float:
    """Tiny Jaccard over whitespace tokens. Good enough for session memory."""
    if not a or not b:
        return 0.0
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
