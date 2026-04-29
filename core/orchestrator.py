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
from core.intent import Classification, Intent, classify
from core.query_enricher import enrich
from core.topic_memory import ConversationWindow, TopicMemory, extract_topic
from generation.llm_client import LLMError, generate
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


@dataclass
class Session:
    """In-process conversation state. One per user/REPL instance."""
    memory: TopicMemory = field(default_factory=TopicMemory)
    window: ConversationWindow = field(default_factory=ConversationWindow)

    def reset(self) -> None:
        self.memory = self.memory.reset()
        self.window.clear()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """Stateful coordinator for a single conversation."""

    def __init__(self, session: Session | None = None) -> None:
        self.session = session or Session()

    def ask(self, query: str) -> Response:
        start = time.perf_counter()

        if not query or not query.strip():
            return self._empty_response(start)

        cls: Classification = classify(query)

        if cls.intent is Intent.RESET_CONTEXT:
            return self._handle_reset(cls, start)

        if cls.intent is Intent.BLOCKED_INTENT:
            return self._handle_blocked(start)

        # Default: ORION_EXPLAIN
        return self._handle_explain(query, start)

    # -------------------- branch handlers --------------------

    def _handle_reset(self, cls: Classification, start: float) -> Response:
        self.session.reset()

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
            )

        return Response(
            answer="Context cleared. Ask me anything about Orion.",
            intent=Intent.RESET_CONTEXT,
            topic=None,
            chunks=[],
            enriched_query=None,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    def _handle_blocked(self, start: float) -> Response:
        topic = self.session.memory.current_topic or "an Orion topic"
        message = settings.BLOCKED_INTENT_MESSAGE.format(topic=topic)
        return Response(
            answer=message,
            intent=Intent.BLOCKED_INTENT,
            topic=self.session.memory.current_topic,
            chunks=[],
            enriched_query=None,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
        )

    def _handle_explain(self, query: str, start: float) -> Response:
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

        try:
            answer = generate(prompt.messages)
        except LLMError as e:
            answer = f"[LLM error] {e}"

        self.session.window.append(user=query, assistant=answer)

        return Response(
            answer=answer,
            intent=Intent.ORION_EXPLAIN,
            topic=new_topic,
            chunks=chunks,
            enriched_query=enriched,
            elapsed_ms=int((time.perf_counter() - start) * 1000),
            prompt_stats=prompt.stats,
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