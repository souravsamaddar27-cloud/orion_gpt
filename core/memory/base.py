"""
Memory store base contract.

All four memory tiers (session, episodic, semantic, procedural) implement
the same minimal interface so the orchestrator can treat them uniformly.

We keep this as a plain ABC rather than a Protocol so unit tests can
inherit defaults (e.g. soft-delete bookkeeping).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from core.contracts import MemoryHit, MemoryItem, MemoryQuery, MemoryType


class MemoryStore(ABC):
    """Abstract per-tier memory store."""

    #: Concrete subclasses MUST set this.
    tier: MemoryType = MemoryType.SESSION

    # ---- write path -------------------------------------------------------

    @abstractmethod
    def add(self, item: MemoryItem) -> MemoryItem:
        """Persist *item* and return the stored representation."""

    def update(self, item: MemoryItem) -> MemoryItem:
        """Replace an existing item by id. Default: delegate to add()."""
        item.updated_at = time.time()
        return self.add(item)

    @abstractmethod
    def delete(self, item_id: str, *, hard: bool = False) -> bool:
        """Soft-delete by default; hard-delete removes the row.

        Returns True if anything was deleted.
        """

    def pin(self, item_id: str, pinned: bool = True) -> bool:
        """Pin/unpin an item so salience treats it as permanent."""
        item = self.get(item_id)
        if item is None:
            return False
        item.pinned = pinned
        item.updated_at = time.time()
        self.update(item)
        return True

    # ---- read path --------------------------------------------------------

    @abstractmethod
    def get(self, item_id: str) -> MemoryItem | None:
        """Return one item by id, or None."""

    @abstractmethod
    def all(self, *, include_deleted: bool = False) -> list[MemoryItem]:
        """Return every item in the store. Used by tests and admin tools."""

    @abstractmethod
    def search(self, query: MemoryQuery) -> list[MemoryHit]:
        """Tier-specific retrieval. Must respect query.session_id/topic/limit."""

    # ---- lifecycle --------------------------------------------------------

    def touch(self, item_id: str) -> None:
        """Record a retrieval — bumps retrieval_count + last_accessed_at."""
        item = self.get(item_id)
        if item is None:
            return
        item.retrieval_count += 1
        item.last_accessed_at = time.time()
        self.update(item)

    def clear(self) -> None:  # pragma: no cover - subclass-specific
        """Optional bulk wipe. Default: iterate hard-delete."""
        for it in self.all(include_deleted=True):
            self.delete(it.id, hard=True)
