"""
Post-generation output validation.

Scans LLM responses for content that violates MVP constraints:
  - Comparison language (single-brain MVP cannot ground comparisons)
  - Ungrounded claims (signals the LLM ignored the context-only rule)

Pure function. No LLM, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.keywords import COMPARISON_KEYWORDS


# Phrases that signal the LLM went beyond the provided context.
_UNGROUNDED_SIGNALS: tuple[str, ...] = (
    "based on my knowledge",
    "based on my training",
    "in general",
    "generally speaking",
    "as an ai",
    "as a language model",
    "outside of the provided context",
    "i don't have access to",
    "from my understanding",
)

FALLBACK_MESSAGE: str = (
    "I wasn't able to produce a reliable answer from the available context. "
    "Could you rephrase your question or ask about a specific Orion topic?"
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of a post-generation validation check."""
    valid: bool
    reason: str | None = None


def validate(response: str) -> ValidationResult:
    """Check an LLM response for MVP constraint violations.

    Returns a ValidationResult with ``valid=True`` if the response passes
    all checks, or ``valid=False`` with a human-readable ``reason`` if a
    violation is detected.
    """
    if not response or not response.strip():
        return ValidationResult(valid=False, reason="empty_response")

    lower = response.lower()

    for kw in COMPARISON_KEYWORDS:
        if kw in lower:
            return ValidationResult(valid=False, reason=f"comparison_language: {kw!r}")

    for signal in _UNGROUNDED_SIGNALS:
        if signal in lower:
            return ValidationResult(valid=False, reason=f"ungrounded_claim: {signal!r}")

    return ValidationResult(valid=True)
