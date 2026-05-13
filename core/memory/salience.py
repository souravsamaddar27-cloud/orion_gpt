"""
Salience scoring for memory items.

Salience is the composite "should I keep / retrieve this?" score.
Five raw signals get linearly combined, then squashed to [0, 1].

    importance         user-set or extracted-from-content importance (0..1)
    emotional_weight   |emotion intensity| (0..1)
    recurrence         count of times the same content has been seen
    future_relevance   model's guess at long-term utility (0..1)
    retrieval_count    cumulative retrievals (proxy for usefulness)

Time decay is applied so old, unrecalled memories fade unless pinned.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.contracts import MemoryItem


# Linear weights. Tweak in settings later.
_W_IMPORTANCE = 0.35
_W_EMOTION = 0.10
_W_RECURRENCE = 0.15
_W_FUTURE = 0.20
_W_RETRIEVAL = 0.20

# Half-life in seconds for time decay (~14 days).
_HALF_LIFE_S = 14 * 24 * 3600

# Normalisation caps so counts don't saturate the score.
_RECURRENCE_CAP = 10
_RETRIEVAL_CAP = 20


def _decay(age_s: float) -> float:
    """Exponential decay factor in (0, 1]. age_s in seconds."""
    if age_s <= 0:
        return 1.0
    return math.exp(-math.log(2) * age_s / _HALF_LIFE_S)


def score(item: "MemoryItem", *, now: float | None = None) -> float:
    """Composite salience in [0, 1]. Pinned items always return 1.0."""
    if item.pinned:
        return 1.0
    if item.deleted:
        return 0.0

    now = now if now is not None else time.time()
    base_ts = item.last_accessed_at or item.updated_at or item.created_at
    age = max(0.0, now - base_ts)

    raw = (
        _W_IMPORTANCE * _clip01(item.importance)
        + _W_EMOTION * _clip01(item.emotional_weight)
        + _W_RECURRENCE * min(1.0, item.recurrence / _RECURRENCE_CAP)
        + _W_FUTURE * _clip01(item.future_relevance)
        + _W_RETRIEVAL * min(1.0, item.retrieval_count / _RETRIEVAL_CAP)
    )
    return round(_clip01(raw) * _decay(age), 6)


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else float(x)
