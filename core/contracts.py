"""
Architectural contracts for Orion's Structured Cognitive System.

Phase 0 deliverable. Every cross-module boundary (intent engine, state
manager, memory orchestrator, planner, retrieval, prompt composer, reflection)
exchanges these typed objects. Plain dataclasses + StrEnums — no Pydantic
dependency, no I/O, no logic. Pure shapes.

Design rules:
    * Frozen by default. Use functional updates (dataclasses.replace).
    * StrEnum so values serialize cleanly to JSON / SQLite.
    * Every field has a sensible default so partial construction is safe
      during early-pipeline stages.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum


# ---------------------------------------------------------------------------
# Intent ontology  (finite — do not balloon this list without review)
# ---------------------------------------------------------------------------

class IntentLabel(StrEnum):
    """Closed ontology of primary intents Orion can route to."""
    EXPLAIN = "explain"
    TROUBLESHOOT = "troubleshoot"
    COMPARE = "compare"
    SUMMARIZE = "summarize"
    CONTINUE = "continue"
    CLARIFY = "clarify"
    PLANNING = "planning"
    EMOTIONAL = "emotional"
    META = "meta"
    RESET = "reset"
    RETRIEVAL = "retrieval"
    MEMORY_REFERENCE = "memory_reference"
    UNKNOWN = "unknown"


class ReasoningMode(StrEnum):
    """
    Two-mode reasoning per the primary-goal doc.

    STRICT_GROUNDED: retrieval mandatory, citations required, refuse if
                     unsupported. Used for codebase / enterprise docs.
    DELIBERATIVE:    planner-driven synthesis. Retrieval optional.
                     Uncertainty must be acknowledged.
    """
    STRICT_GROUNDED = "strict_grounded"
    DELIBERATIVE = "deliberative"


class Emotion(StrEnum):
    NEUTRAL = "neutral"
    FRUSTRATED = "frustrated"
    CONFUSED = "confused"
    CURIOUS = "curious"
    URGENT = "urgent"
    POSITIVE = "positive"


class ConversationMode(StrEnum):
    """Coarse interaction mode chosen by the state manager."""
    TECHNICAL = "technical"
    RESEARCH = "research"
    TUTORING = "tutoring"
    COMPARATIVE = "comparative"
    CASUAL = "casual"


# ---------------------------------------------------------------------------
# IntentResult  (output of Semantic Intent Engine)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IntentResult:
    primary_intent: IntentLabel = IntentLabel.UNKNOWN
    secondary_intents: tuple[IntentLabel, ...] = ()
    emotion: Emotion = Emotion.NEUTRAL
    tone: str = "neutral"
    confidence: float = 0.0
    reasoning_mode: ReasoningMode = ReasoningMode.STRICT_GROUNDED
    requires_retrieval: bool = True
    requires_memory: bool = False
    requires_clarification: bool = False
    topic_candidates: tuple[str, ...] = ()
    goal_candidates: tuple[str, ...] = ()
    # Free-form extras that don't deserve a typed slot yet.
    metadata: dict = field(default_factory=dict)
    # Carry-over from legacy RESET handling — text remaining after a reset
    # keyword in the same turn.
    remainder: str | None = None


# ---------------------------------------------------------------------------
# ConversationState  (output of Conversation State Manager — NOT memory)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConversationState:
    active_topic: str | None = None
    active_goal: str | None = None
    conversation_mode: ConversationMode = ConversationMode.TECHNICAL
    emotion_state: Emotion = Emotion.NEUTRAL
    intent_stack: tuple[IntentLabel, ...] = ()
    clarification_pending: bool = False
    session_stage: str = "active"   # "active" | "stale" | "reset"
    turn_count: int = 0


# ---------------------------------------------------------------------------
# MemoryItem  (unit of storage across all four memory tiers)
# ---------------------------------------------------------------------------

class MemoryType(StrEnum):
    SESSION = "session"        # short-lived, current discussion
    EPISODIC = "episodic"      # timeline of events / interactions
    SEMANTIC = "semantic"      # stable facts about user / project
    PROCEDURAL = "procedural"  # behavioral preferences / interaction style


@dataclass
class MemoryItem:
    """One stored piece of memory. Mutable: salience/retrieval_count evolve."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    type: MemoryType = MemoryType.SESSION
    content: str = ""
    # Free-form structured payload (entities, links, etc.)
    payload: dict = field(default_factory=dict)
    # Salience signals (see core.memory.salience)
    importance: float = 0.0
    emotional_weight: float = 0.0
    recurrence: int = 0
    future_relevance: float = 0.0
    retrieval_count: int = 0
    # Lineage
    session_id: str | None = None
    topic: str | None = None
    tags: tuple[str, ...] = ()
    # Lifecycle
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_accessed_at: float | None = None
    pinned: bool = False           # user-pinned → never decays
    deleted: bool = False          # soft delete (editable memory contract)

    @property
    def salience(self) -> float:
        """Composite salience score in [0, 1]. See salience.score()."""
        # Authoritative computation lives in core.memory.salience.
        from core.memory.salience import score as _score
        return _score(self)


# ---------------------------------------------------------------------------
# Memory retrieval query / result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryQuery:
    text: str = ""
    types: tuple[MemoryType, ...] = ()
    session_id: str | None = None
    topic: str | None = None
    top_k: int = 5
    min_salience: float = 0.0


@dataclass(frozen=True)
class MemoryHit:
    item: MemoryItem
    score: float                    # composite (similarity + salience)
    similarity: float = 0.0


# ---------------------------------------------------------------------------
# PlanResult  (Phase 4 — defined now so downstream code can type against it)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanResult:
    action: str = "answer"          # retrieve_and_answer | clarify | recall | reject | ...
    memory_lookup: bool = False
    retrieval_required: bool = True
    clarification_required: bool = False
    memory_writeback: bool = True
    reasoning_mode: ReasoningMode = ReasoningMode.STRICT_GROUNDED
    notes: str = ""


# ---------------------------------------------------------------------------
# ResponseResult  (final pipeline output — superset of legacy Response)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResponseResult:
    answer: str = ""
    intent: IntentResult = field(default_factory=IntentResult)
    state: ConversationState = field(default_factory=ConversationState)
    plan: PlanResult = field(default_factory=PlanResult)
    memory_hits: tuple[MemoryHit, ...] = ()
    elapsed_ms: int = 0
    metadata: dict = field(default_factory=dict)
