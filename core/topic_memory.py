"""
Tiny structured state for conversational RAG.

Two separate concerns, kept deliberately separate:

    TopicMemory        — a structured record of the current topic. Drives
                         query enrichment and therefore retrieval.
    ConversationWindow — a bounded sliding buffer of (user, assistant) turns.
                         Used ONLY for pronoun/continuity resolution in the
                         prompt; MUST NOT influence retrieval.

Pure state objects. No I/O, no network, no LLM.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque

from config import settings
from config.keywords import ORION_DOMAINS


# ---------------------------------------------------------------------------
# Topic memory
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TopicMemory:
    """Structured, short-lived topic state. Functional updates only."""
    current_topic: str | None = None
    turn_count: int = 0
    last_intent: str | None = None
    source: str = "none"   # "explicit" | "inherited" | "none"

    def update(
        self,
        *,
        topic: str | None,
        intent: str,
        source: str,
    ) -> "TopicMemory":
        """Return a new TopicMemory reflecting the current turn."""
        return TopicMemory(
            current_topic=topic,
            turn_count=self.turn_count + 1 if topic == self.current_topic else 1,
            last_intent=intent,
            source=source,
        )

    def reset(self) -> "TopicMemory":
        """Return a fresh empty TopicMemory (used on RESET_CONTEXT)."""
        return TopicMemory()

    def is_stale(self) -> bool:
        """True when the topic has persisted past the configured staleness limit."""
        return (
            self.current_topic is not None
            and self.turn_count > settings.TOPIC_STALE_WARN_AFTER
        )


# ---------------------------------------------------------------------------
# Conversation window
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    user: str
    assistant: str


class ConversationWindow:
    """Bounded sliding buffer of (user, assistant) turn pairs."""

    def __init__(self, maxlen: int | None = None) -> None:
        size = maxlen if maxlen is not None else settings.CONVERSATION_WINDOW_SIZE
        if size <= 0:
            raise ValueError(f"window size must be > 0, got {size}")
        self._buf: Deque[Turn] = deque(maxlen=size)

    def append(self, user: str, assistant: str) -> None:
        self._buf.append(Turn(user=user, assistant=assistant))

    def clear(self) -> None:
        self._buf.clear()

    def turns(self) -> list[Turn]:
        """Snapshot of the current window, oldest first."""
        return list(self._buf)

    def __len__(self) -> int:
        return len(self._buf)


# ---------------------------------------------------------------------------
# Topic extraction
# ---------------------------------------------------------------------------

# Sorted longest-first so "smartsync astra" matches before "smartsync".
_DOMAINS_SORTED: tuple[str, ...] = tuple(
    sorted(ORION_DOMAINS, key=len, reverse=True)
)


def extract_topic(query: str) -> str | None:
    """
    Return the longest ORION_DOMAINS entry found in the query, or None.

    Case-insensitive. Returns the canonical keyword as listed in
    config/keywords.py (not the original query substring).
    """
    if not query:
        return None
    q_lower = query.lower()
    for domain in _DOMAINS_SORTED:
        if domain in q_lower:
            return domain
    return None