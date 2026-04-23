"""
Deterministic intent classification.

Three branches, checked in order:
    1. RESET_CONTEXT  — query starts with (or contains) a reset keyword.
                        Remaining text after the reset phrase is returned as
                        'remainder' so the orchestrator can re-run it as a
                        fresh ORION_EXPLAIN in the same turn.
    2. BLOCKED_INTENT — query contains a comparison keyword.
    3. ORION_EXPLAIN  — default.

Pure function, no LLM, no memory, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from config.keywords import COMPARISON_KEYWORDS, RESET_KEYWORDS


class Intent(StrEnum):
    RESET_CONTEXT = "RESET_CONTEXT"
    BLOCKED_INTENT = "BLOCKED_INTENT"
    ORION_EXPLAIN = "ORION_EXPLAIN"


@dataclass(frozen=True)
class Classification:
    intent: Intent
    remainder: str | None = None


def _match_reset(q_lower: str) -> str | None:
    """Return the matched reset keyword, or None."""
    for kw in RESET_KEYWORDS:
        if kw in q_lower:
            return kw
    return None


def _strip_reset_prefix(query: str, matched_kw: str) -> str:
    """
    Return the text after the reset keyword, cleaned of leading punctuation
    and whitespace. Case-insensitive match; casing of the remainder preserved.
    """
    q_lower = query.lower()
    idx = q_lower.find(matched_kw)
    if idx < 0:
        return ""  # should not happen — caller already confirmed a match
    tail = query[idx + len(matched_kw):]
    # Trim leading connectors like ", and now tell me..."
    return tail.lstrip(" ,.;:!?-").strip()


def classify(query: str) -> Classification:
    """Classify a single user query. Empty/whitespace input -> ORION_EXPLAIN."""
    if not query or not query.strip():
        return Classification(intent=Intent.ORION_EXPLAIN)

    q_lower = query.lower()

    matched = _match_reset(q_lower)
    if matched is not None:
        remainder = _strip_reset_prefix(query, matched)
        return Classification(
            intent=Intent.RESET_CONTEXT,
            remainder=remainder if remainder else None,
        )

    for kw in COMPARISON_KEYWORDS:
        if kw in q_lower:
            return Classification(intent=Intent.BLOCKED_INTENT)

    return Classification(intent=Intent.ORION_EXPLAIN)