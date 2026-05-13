"""
Memory Orchestrator — unified façade over all four memory tiers.

Implements the lifecycle:

    Extract -> Score -> Classify -> Store -> Retrieve -> Decay -> Summarise

Phase 3 (this module) ships Extract/Score/Classify/Store/Retrieve. Decay is
handled inline by :mod:`core.memory.salience` (exponential half-life on read).
Summarisation is deferred to Phase 5 when long-context summariser arrives.

Public API
----------
    remember(content, ...)       -- one-shot ingest with auto-classification
    recall(query, ...)           -- cross-tier retrieval, fused & ranked
    forget(item_id)              -- soft-delete (editable memory contract)
    pin(item_id)                 -- promote to permanent
    snapshot(session_id)         -- inspect everything (admin / UI)
    on_reset(session_id)         -- wipe session tier only

The orchestrator is the ONLY object the pipeline imports. Tier stores stay
internal so we can swap backends (sqlite -> vector DB) without churn.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Iterable
from config import settings
from core.contracts import (
    Emotion,
    IntentLabel,
    IntentResult,
    MemoryHit,
    MemoryItem,
    MemoryQuery,
    MemoryType,
)
from core.memory.base import MemoryStore
from core.memory.episodic import (
    EpisodicMemoryStore,
    ProceduralMemoryStore,
    SemanticMemoryStore,
)
from core.memory.salience import score as salience_score
from core.memory.session import SessionMemoryStore


# Default importance threshold for promoting session -> long-term tiers.
_DEFAULT_PROMOTE_THRESHOLD = getattr(settings, "MEMORY_PROMOTE_THRESHOLD", 0.7)


class MemoryOrchestrator:
    """Unified entry point to the four memory tiers."""

    def __init__(
        self,
        *,
        session: SessionMemoryStore | None = None,
        episodic: EpisodicMemoryStore | None = None,
        semantic: SemanticMemoryStore | None = None,
        procedural: ProceduralMemoryStore | None = None,
        promote_threshold: float = _DEFAULT_PROMOTE_THRESHOLD,
    ) -> None:
        self.session = session or SessionMemoryStore()
        self.episodic = episodic or EpisodicMemoryStore()
        self.semantic = semantic or SemanticMemoryStore()
        self.procedural = procedural or ProceduralMemoryStore()
        self._promote_threshold = promote_threshold

    # ------------------------------------------------------------------
    # Internal: tier router
    # ------------------------------------------------------------------

    def _store_for(self, tier: MemoryType) -> MemoryStore:
        return {
            MemoryType.SESSION: self.session,
            MemoryType.EPISODIC: self.episodic,
            MemoryType.SEMANTIC: self.semantic,
            MemoryType.PROCEDURAL: self.procedural,
        }[tier]

    def _all_stores(self) -> list[MemoryStore]:
        return [self.session, self.episodic, self.semantic, self.procedural]

    # ------------------------------------------------------------------
    # Extract / Classify
    # ------------------------------------------------------------------

    @staticmethod
    def classify(content: str, intent: IntentResult | None = None) -> MemoryType:
        """
        Heuristic classifier: which tier does this content belong to?

        Rules of thumb (cheap, deterministic):
            * preferences / "I prefer ..."   -> PROCEDURAL
            * stable facts ("X is Y")        -> SEMANTIC
            * everything else                -> EPISODIC
            * very short / continuation      -> SESSION

        The intent (if provided) overrides for known cases.
        """
        text = (content or "").strip().lower()
        if not text:
            return MemoryType.SESSION

        if intent is not None:
            if intent.primary_intent in (IntentLabel.CONTINUE, IntentLabel.CLARIFY):
                return MemoryType.SESSION
            if intent.emotion in (Emotion.FRUSTRATED, Emotion.URGENT):
                # Emotional events worth keeping for adaptation.
                return MemoryType.EPISODIC

        # Lexical heuristics
        if any(p in text for p in (
            "i prefer", "i like", "i always", "i usually", "please ",
            "don't ", "do not ", "use ", "i want you to",
        )):
            return MemoryType.PROCEDURAL

        if any(p in text for p in (
            " is ", " are ", " was ", " were ",
            "project ", "i am working on", "i'm working on",
            "user is", "my name is",
        )):
            return MemoryType.SEMANTIC

        return MemoryType.EPISODIC

    @staticmethod
    def extract_signals(content: str, intent: IntentResult | None = None) -> dict:
        """Cheap salience-signal extraction (no LLM)."""
        text = content or ""
        n = len(text)

        # Importance: longer & question-heavy content -> higher prior.
        importance = min(1.0, 0.3 + n / 500.0)
        if intent and intent.confidence >= 0.7:
            importance = max(importance, 0.6)

        # Emotional weight from intent
        emo_w = 0.0
        if intent:
            emo_w = {
                Emotion.NEUTRAL: 0.0,
                Emotion.CURIOUS: 0.2,
                Emotion.POSITIVE: 0.3,
                Emotion.CONFUSED: 0.5,
                Emotion.FRUSTRATED: 0.8,
                Emotion.URGENT: 0.9,
            }.get(intent.emotion, 0.0)

        # Future relevance: planning / semantic facts tend to be reused.
        future = 0.4
        if intent and intent.primary_intent in (IntentLabel.PLANNING,):
            future = 0.8

        return {
            "importance": round(importance, 3),
            "emotional_weight": round(emo_w, 3),
            "future_relevance": round(future, 3),
        }

    # ------------------------------------------------------------------
    # Remember (write)
    # ------------------------------------------------------------------

    def remember(
        self,
        content: str,
        *,
        session_id: str | None = None,
        topic: str | None = None,
        intent: IntentResult | None = None,
        tier: MemoryType | None = None,
        tags: Iterable[str] = (),
        payload: dict | None = None,
    ) -> MemoryItem:
        """
        Ingest a piece of memory. Auto-classifies tier and signals unless
        overridden. Returns the stored MemoryItem.
        """
        if not content or not content.strip():
            raise ValueError("content must be non-empty")

        tier = tier or self.classify(content, intent)
        signals = self.extract_signals(content, intent)

        item = MemoryItem(
            type=tier,
            content=content.strip(),
            payload=payload or {},
            session_id=session_id,
            topic=topic,
            tags=tuple(tags),
            importance=signals["importance"],
            emotional_weight=signals["emotional_weight"],
            future_relevance=signals["future_relevance"],
        )

        # Session tier accepts everything; long-term tiers gate on salience.
        if tier is MemoryType.SESSION:
            return self.session.add(item)

        if salience_score(item) >= self._promote_threshold:
            return self._store_for(tier).add(item)

        # Below threshold: demote to session so it's still reachable this turn.
        item.type = MemoryType.SESSION
        return self.session.add(item)

    # ------------------------------------------------------------------
    # Recall (read)
    # ------------------------------------------------------------------

    def recall(
        self,
        text: str,
        *,
        session_id: str | None = None,
        topic: str | None = None,
        types: Iterable[MemoryType] | None = None,
        top_k: int = 5,
        min_salience: float = 0.0,
    ) -> list[MemoryHit]:
        """Cross-tier retrieval. Returns top_k hits fused across tiers."""
        tiers = tuple(types) if types else tuple(MemoryType)
        q = MemoryQuery(
            text=text,
            types=tiers,
            session_id=session_id,
            topic=topic,
            top_k=top_k,
            min_salience=min_salience,
        )

        merged: list[MemoryHit] = []
        for tier in tiers:
            store = self._store_for(tier)
            merged.extend(store.search(q))

        merged.sort(key=lambda h: h.score, reverse=True)
        chosen = merged[:top_k]

        # Touch retrieved items (bumps retrieval_count + last_accessed_at).
        now = time.time()
        for h in chosen:
            store = self._store_for(h.item.type)
            store.touch(h.item.id)
        return chosen

    # ------------------------------------------------------------------
    # Editable memory
    # ------------------------------------------------------------------

    def forget(self, item_id: str, *, hard: bool = False) -> bool:
        for store in self._all_stores():
            if store.delete(item_id, hard=hard):
                return True
        return False

    def pin(self, item_id: str, pinned: bool = True) -> bool:
        for store in self._all_stores():
            if store.pin(item_id, pinned=pinned):
                return True
        return False

    # ------------------------------------------------------------------
    # Admin / introspection
    # ------------------------------------------------------------------

    def snapshot(
        self,
        *,
        session_id: str | None = None,
        include_deleted: bool = False,
    ) -> dict[MemoryType, list[MemoryItem]]:
        out: dict[MemoryType, list[MemoryItem]] = {}
        for store in self._all_stores():
            items = store.all(include_deleted=include_deleted)
            if session_id:
                items = [
                    it for it in items
                    if it.session_id == session_id or it.type is not MemoryType.SESSION
                ]
            out[store.tier] = items
        return out

    def on_reset(self, session_id: str) -> None:
        """RESET_CONTEXT hook: clear session tier only.

        Long-term tiers (episodic/semantic/procedural) are preserved because
        the docs require persistent memory survival across sessions.
        """
        self.session.clear_session(session_id)
