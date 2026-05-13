"""
Legacy intent shim — delegates to :mod:`core.semantic_intent`.

The orchestrator and tests still import :class:`Intent` and :func:`classify`
from this module. Internally we route to the Semantic Intent Engine (v1)
and map its :class:`IntentResult` back to the legacy three-value enum.

Mapping
-------
    semantic IntentLabel.RESET     -> Intent.RESET_CONTEXT
    semantic IntentLabel.COMPARE   -> Intent.BLOCKED_INTENT
    everything else                -> Intent.ORION_EXPLAIN

Callers that want the full structured result should import
:func:`core.semantic_intent.classify` directly, or read
:attr:`Classification.semantic`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from core.contracts import IntentLabel, IntentResult
from core.semantic_intent import classify as _semantic_classify


class Intent(StrEnum):
    RESET_CONTEXT = "RESET_CONTEXT"
    BLOCKED_INTENT = "BLOCKED_INTENT"
    ORION_EXPLAIN = "ORION_EXPLAIN"


@dataclass(frozen=True)
class Classification:
    intent: Intent
    remainder: str | None = None
    semantic: IntentResult | None = None  # full structured result


_SEMANTIC_TO_LEGACY: dict[IntentLabel, Intent] = {
    IntentLabel.RESET: Intent.RESET_CONTEXT,
    IntentLabel.COMPARE: Intent.BLOCKED_INTENT,
}


def classify(query: str, *, semantic: bool = True) -> Classification:
    """Classify *query* and return the legacy :class:`Classification`."""
    result = _semantic_classify(query, semantic=semantic)
    legacy = _SEMANTIC_TO_LEGACY.get(result.primary_intent, Intent.ORION_EXPLAIN)
    return Classification(
        intent=legacy,
        remainder=result.remainder,
        semantic=result,
    )


__all__ = ["Intent", "Classification", "classify"]
