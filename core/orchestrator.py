"""
Conductor for the Orion RAG pipeline.

Sequences the deterministic modules (intent, memory, enricher, retriever,
prompt builder, llm client) into a single ask() call. Holds the
per-session state (TopicMemory + ConversationWindow) as instance fields.

No retrieval/prompting/LLM logic lives here — only sequencing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from config import settings
from config.keywords import TOPIC_SWITCH_KEYWORDS
from core.contracts import ConversationState, IntentResult, MemoryHit
from core.intent import Classification, Intent, classify
from core.memory import MemoryOrchestrator
from core.output_validator import FALLBACK_MESSAGE, validate as validate_output
from core.query_enricher import enrich
from core.state import ConversationStateManager
from core.topic_memory import ConversationWindow, TopicMemory, extract_topic
from generation.llm_client import LLMError, generate, generate_stream
from generation.prompt_builder import build_prompt
from retrieval.retriever import RetrievedChunk, retrieve


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Response:
    answer: str
    intent: Intent
    topic: str | None
    chunks: list[RetrievedChunk]
    enriched_query: str | None
    elapsed_ms: int
    prompt_stats: dict | None = None
    # Phase 1/2/3 additions — populated every turn; safe to ignore.
    semantic_intent: IntentResult | None = None
    memory_hits: tuple[MemoryHit, ...] = ()
    state: ConversationState | None = None


@dataclass
class Session:
    """In-process conversation state. One per user/REPL instance."""
    memory: TopicMemory = field(default_factory=TopicMemory)
    window: ConversationWindow = field(default_factory=ConversationWindow)
    state: ConversationState = field(default_factory=ConversationState)
    # Stable identifier so long-term memory tiers can attribute writes.
    session_id: str = field(default_factory=lambda: __import__("uuid").uuid4().hex)

    def reset(self) -> None:
        self.memory = self.memory.reset()
        self.window.clear()
        self.state = ConversationState()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """Stateful coordinator for a single conversation."""

    # Module-level singleton so multiple sessions share the long-term memory DB.
    _memory_singleton: MemoryOrchestrator | None = None
    # State manager is stateless; one instance shared across sessions is fine.
    _state_mgr: ConversationStateManager = ConversationStateManager()

    def __init__(
        self,
        session: Session | None = None,
        *,
        memory: MemoryOrchestrator | None = None,
    ) -> None:
        self.session = session or Session()
        self.memory_orch = memory or self._get_memory()

    @classmethod
    def _get_memory(cls) -> MemoryOrchestrator:
        if cls._memory_singleton is None:
            cls._memory_singleton = MemoryOrchestrator()
        return cls._memory_singleton

    def ask(self, query: str) -> Response:
        start = time.perf_counter()

        if not query or not query.strip():
            return self._empty_response(start)

        cls: Classification = classify(query)

        if cls.intent is Intent.RESET_CONTEXT:
            return self._handle_reset(cls, start)

        if cls.intent is Intent.BLOCKED_INTENT:
            return self._handle_blocked(cls, start)

        # Default: ORION_EXPLAIN
        return self._handle_explain(query, cls, start)

    # -------------------- branch handlers --------------------

    def _handle_reset(self, cls: Classification, start: float) -> Response:
        self.session.reset()
        self.memory_orch.on_reset(self.session.session_id)
        # State manager records a "reset" turn — wipes goal/emotion/etc.
        self.session.state = self._state_mgr.update(
            self.session.state,
            cls.semantic or IntentResult(),
            topic=None,
            is_stale=False,
            is_reset=True,
        )

        if cls.remainder:
            # Reprocess the remainder as a fresh turn. Recursion depth <= 1
            # because the remainder has had its reset prefix stripped.
            inner = self.ask(cls.remainder)
            # Preserve the fact that this turn started with a reset, but
            # carry the real answer forward.
            return Response(
                answer=inner.answer,
                intent=Intent.RESET_CONTEXT,
                topic=inner.topic,
                chunks=inner.chunks,
                enriched_query=inner.enriched_query,
                elapsed_ms=int((time.perf_counter() - start) * 1000),
                prompt_stats=inner.prompt_stats,
                semantic_intent=cls.semantic,
                memory_hits=inner.memory_hits,
                state=inner.state,
            )

        return Response(
            answer="Context cleared. Ask me anything about Orion.",
            intent=Intent.RESET_CONTEXT,
            topic=None,
            chunks=[],
            enriched_query=None,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
            semantic_intent=cls.semantic,
            state=self.session.state,
        )

    def _handle_blocked(self, cls: Classification, start: float) -> Response:
        topic = self.session.memory.current_topic or "an Orion topic"
        message = settings.BLOCKED_INTENT_MESSAGE.format(topic=topic)
        # Even blocked turns advance state — the user is still talking to us.
        self.session.state = self._state_mgr.update(
            self.session.state,
            cls.semantic or IntentResult(),
            topic=self.session.memory.current_topic,
            is_stale=self.session.memory.is_stale(),
        )
        return Response(
            answer=message,
            intent=Intent.BLOCKED_INTENT,
            topic=self.session.memory.current_topic,
            chunks=[],
            enriched_query=None,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
            semantic_intent=cls.semantic,
            state=self.session.state,
        )

    def _handle_explain(self, query: str, cls: Classification, start: float) -> Response:
        # Check for "go back" to previous topic
        q_lower = query.lower()
        go_back = any(kw in q_lower for kw in TOPIC_SWITCH_KEYWORDS)

        # Topic: explicit match wins; "go back" resolves to previous; else inherit.
        explicit = extract_topic(query)
        if explicit is not None:
            new_topic, source = explicit, "explicit"
        elif go_back and self.session.memory.previous_topic is not None:
            new_topic, source = self.session.memory.previous_topic, "explicit"
        elif self.session.memory.current_topic is not None:
            new_topic, source = self.session.memory.current_topic, "inherited"
        else:
            new_topic, source = None, "none"

        self.session.memory = self.session.memory.update(
            topic=new_topic,
            intent=Intent.ORION_EXPLAIN.value,
            source=source,
        )

        # Advance conversation state (Phase 2). Done after TopicMemory
        # update so is_stale() reflects this turn.
        self.session.state = self._state_mgr.update(
            self.session.state,
            cls.semantic or IntentResult(),
            topic=new_topic,
            is_stale=self.session.memory.is_stale(),
        )

        enriched = enrich(
            query,
            new_topic,
            fallback_topic=(
                self.session.memory.previous_topic
                if self.session.memory.is_stale()
                else None
            ),
        )

        # Memory recall — best-effort, never fatal.
        memory_hits: tuple[MemoryHit, ...] = ()
        try:
            hits = self.memory_orch.recall(
                enriched,
                session_id=self.session.session_id,
                topic=new_topic,
                top_k=settings.MEMORY_RECALL_TOP_K,
                min_salience=settings.MEMORY_RECALL_MIN_SALIENCE,
            )
            memory_hits = tuple(hits)
        except Exception:  # noqa: BLE001
            memory_hits = ()

        chunks = retrieve(enriched, top_k=settings.FAISS_TOP_K)
        prompt = build_prompt(
            query=enriched,
            chunks=chunks,
            window=self.session.window,
            topic=new_topic,
        )

        try:
            answer = generate(prompt.messages)
        except LLMError as e:
            answer = f"[LLM error] {e}"

        check = validate_output(answer)
        if not check.valid:
            answer = FALLBACK_MESSAGE

        self.session.window.append(user=query, assistant=answer)

        # Memory writeback — auto-classify the user's turn.
        try:
            self.memory_orch.remember(
                query,
                session_id=self.session.session_id,
                topic=new_topic,
                intent=cls.semantic,
            )
        except Exception:  # noqa: BLE001
            pass

        return Response(
            answer=answer,
            intent=Intent.ORION_EXPLAIN,
            topic=new_topic,
            chunks=chunks,
            enriched_query=enriched,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
            prompt_stats=prompt.stats,
            semantic_intent=cls.semantic,
            memory_hits=memory_hits,
            state=self.session.state,
        )

    # -------------------- helpers --------------------

    @staticmethod
    def _empty_response(start: float) -> Response:
        return Response(
            answer="(empty query)",
            intent=Intent.ORION_EXPLAIN,
            topic=None,
            chunks=[],
            enriched_query=None,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    # -------------------- streaming --------------------

    def ask_stream(self, query: str):
        """
        Generator version of ask() for streaming responses.

        Yields token strings from the LLM. After exhausting the generator,
        the conversation window is updated with the full response.

        For non-explain intents (reset, blocked, empty), yields the full
        answer as a single token.
        """
        from collections.abc import Generator

        start = time.perf_counter()

        if not query or not query.strip():
            yield "(empty query)"
            return

        cls: Classification = classify(query)

        if cls.intent is Intent.RESET_CONTEXT:
            self.session.reset()
            self.memory_orch.on_reset(self.session.session_id)
            self.session.state = self._state_mgr.update(
                self.session.state,
                cls.semantic or IntentResult(),
                topic=None,
                is_reset=True,
            )
            if cls.remainder:
                yield from self.ask_stream(cls.remainder)
            else:
                yield "Context cleared. Ask me anything about Orion."
            return

        if cls.intent is Intent.BLOCKED_INTENT:
            topic = self.session.memory.current_topic or "an Orion topic"
            self.session.state = self._state_mgr.update(
                self.session.state,
                cls.semantic or IntentResult(),
                topic=self.session.memory.current_topic,
                is_stale=self.session.memory.is_stale(),
            )
            yield settings.BLOCKED_INTENT_MESSAGE.format(topic=topic)
            return

        # ORION_EXPLAIN — full RAG pipeline with streaming LLM
        q_lower = query.lower()
        go_back = any(kw in q_lower for kw in TOPIC_SWITCH_KEYWORDS)

        explicit = extract_topic(query)
        if explicit is not None:
            new_topic, source = explicit, "explicit"
        elif go_back and self.session.memory.previous_topic is not None:
            new_topic, source = self.session.memory.previous_topic, "explicit"
        elif self.session.memory.current_topic is not None:
            new_topic, source = self.session.memory.current_topic, "inherited"
        else:
            new_topic, source = None, "none"

        self.session.memory = self.session.memory.update(
            topic=new_topic,
            intent=Intent.ORION_EXPLAIN.value,
            source=source,
        )

        # Advance conversation state (Phase 2).
        self.session.state = self._state_mgr.update(
            self.session.state,
            cls.semantic or IntentResult(),
            topic=new_topic,
            is_stale=self.session.memory.is_stale(),
        )

        enriched = enrich(
            query,
            new_topic,
            fallback_topic=(
                self.session.memory.previous_topic
                if self.session.memory.is_stale()
                else None
            ),
        )
        chunks = retrieve(enriched, top_k=settings.FAISS_TOP_K)
        prompt = build_prompt(
            query=enriched,
            chunks=chunks,
            window=self.session.window,
            topic=new_topic,
        )

        full_answer = []
        try:
            for token in generate_stream(prompt.messages):
                full_answer.append(token)
                yield token
        except LLMError as e:
            error_msg = f"[LLM error] {e}"
            full_answer.append(error_msg)
            yield error_msg

        answer_text = "".join(full_answer).strip()
        check = validate_output(answer_text)
        if not check.valid:
            # Can't un-stream, but record the fallback in window
            answer_text = FALLBACK_MESSAGE

        self.session.window.append(user=query, assistant=answer_text)

        # Memory writeback — best-effort.
        try:
            self.memory_orch.remember(
                query,
                session_id=self.session.session_id,
                topic=new_topic,
                intent=cls.semantic,
            )
        except Exception:  # noqa: BLE001
            pass