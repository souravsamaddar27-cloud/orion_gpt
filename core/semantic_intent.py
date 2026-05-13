"""
Semantic Intent Engine v1.

Hybrid classifier that replaces the legacy keyword-only intent module.

Pipeline (cheap → expensive):
    1. Hard rules: RESET, BLOCKED comparison, empty input.
    2. Keyword priors: lightweight bag-of-phrases hits per intent.
    3. Embedding similarity: query encoded once, compared against seed
       exemplars for each intent label (cosine).
    4. Fusion: weighted sum of keyword & semantic scores → top-1.
    5. Auxiliary inference: emotion, reasoning mode, requires_* flags,
       topic candidates.

Returns a fully-populated :class:`IntentResult`. Does NOT call the LLM in v1;
an `llm_arbitrate=True` hook is reserved for low-confidence cases.

This module is pure-Python at import time. The embedder is loaded lazily
on first classify() call, so unit tests that monkeypatch the encoder pay no
cold-start cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

from config import settings
from config.keywords import (
    COMPARISON_KEYWORDS,
    RESET_KEYWORDS,
    TOPIC_SWITCH_KEYWORDS,
)
from core.contracts import (
    ConversationMode,
    Emotion,
    IntentLabel,
    IntentResult,
    ReasoningMode,
)
from core.topic_memory import extract_topic


# ---------------------------------------------------------------------------
# Seed exemplars per intent (hand-curated, short, high-signal)
# ---------------------------------------------------------------------------

_SEED_EXEMPLARS: dict[IntentLabel, tuple[str, ...]] = {
    IntentLabel.EXPLAIN: (
        "what is this",
        "explain how this works",
        "describe the architecture",
        "tell me about the component",
        "how does identity management work",
    ),
    IntentLabel.TROUBLESHOOT: (
        "why is this failing",
        "the build is broken",
        "I am getting an error",
        "this does not work",
        "fix the bug",
        "debug this issue",
    ),
    IntentLabel.COMPARE: (
        "compare a and b",
        "what is the difference between x and y",
        "x versus y",
        "pros and cons of",
        "which is better",
    ),
    IntentLabel.SUMMARIZE: (
        "summarize this",
        "give me a tldr",
        "short summary please",
        "in brief, what is",
    ),
    IntentLabel.CONTINUE: (
        "go on",
        "continue",
        "tell me more",
        "and then",
        "keep going",
    ),
    IntentLabel.CLARIFY: (
        "what do you mean",
        "I do not understand",
        "can you clarify",
        "be more specific",
    ),
    IntentLabel.PLANNING: (
        "how should I build this",
        "what is the roadmap",
        "plan the implementation",
        "steps to design",
        "architect a solution",
    ),
    IntentLabel.EMOTIONAL: (
        "I am frustrated",
        "this is annoying",
        "I am stuck and tired",
        "I give up",
        "this is confusing me",
    ),
    IntentLabel.META: (
        "what can you do",
        "who are you",
        "what model are you",
        "how do you work",
    ),
    IntentLabel.RESET: (
        "forget that",
        "start over",
        "new topic",
        "clear context",
    ),
    IntentLabel.RETRIEVAL: (
        "find the document about",
        "look up",
        "search for",
        "show me references for",
    ),
    IntentLabel.MEMORY_REFERENCE: (
        "as we discussed earlier",
        "you said before",
        "remember when",
        "going back to what we said",
    ),
}


# Reasoning mode mapping per intent. Strict-grounded for code/docs lookups;
# deliberative for synthesis-like intents.
_INTENT_MODE: dict[IntentLabel, ReasoningMode] = {
    IntentLabel.EXPLAIN: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.TROUBLESHOOT: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.RETRIEVAL: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.SUMMARIZE: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.COMPARE: ReasoningMode.DELIBERATIVE,
    IntentLabel.PLANNING: ReasoningMode.DELIBERATIVE,
    IntentLabel.CONTINUE: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.CLARIFY: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.EMOTIONAL: ReasoningMode.DELIBERATIVE,
    IntentLabel.META: ReasoningMode.DELIBERATIVE,
    IntentLabel.RESET: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.MEMORY_REFERENCE: ReasoningMode.STRICT_GROUNDED,
    IntentLabel.UNKNOWN: ReasoningMode.STRICT_GROUNDED,
}


# Lightweight emotion lexicon. Replace with a learned model later.
_EMOTION_LEXICON: dict[Emotion, tuple[str, ...]] = {
    Emotion.FRUSTRATED: (
        "frustrated", "frustrating", "annoyed", "annoying", "angry", "fed up",
        "stuck", "ugh", "broken again", "still failing",
    ),
    Emotion.CONFUSED: (
        "confused", "don't understand", "do not understand", "no idea",
        "lost", "unclear", "what does that mean",
    ),
    Emotion.URGENT: (
        "asap", "urgent", "right now", "immediately", "deadline",
    ),
    Emotion.CURIOUS: (
        "curious", "interesting", "wonder", "i wonder", "why does",
    ),
    Emotion.POSITIVE: (
        "thanks", "thank you", "great", "perfect", "awesome", "love it",
    ),
}


# ---------------------------------------------------------------------------
# Embedding (lazy)
# ---------------------------------------------------------------------------

_EncodeFn = Callable[[list[str]], np.ndarray]


def _default_encoder() -> _EncodeFn:
    """Late import so tests can monkeypatch before first use."""
    from retrieval.embedder import embed
    return lambda texts: embed(texts)


# Active encoder (rebindable via set_encoder() for tests).
_ENCODER: _EncodeFn | None = None


def set_encoder(encoder: _EncodeFn | None) -> None:
    """Override the encoder. Pass None to reset to the default."""
    global _ENCODER, _EXEMPLAR_CACHE
    _ENCODER = encoder
    _EXEMPLAR_CACHE = None  # invalidate


def _encoder() -> _EncodeFn:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = _default_encoder()
    return _ENCODER


# Cached exemplar matrix: (labels, matrix) so cosine sim is one matmul.
_EXEMPLAR_CACHE: tuple[tuple[IntentLabel, ...], np.ndarray] | None = None


def _exemplar_matrix() -> tuple[tuple[IntentLabel, ...], np.ndarray]:
    """Encode all seed exemplars once and cache the (label-per-row, matrix)."""
    global _EXEMPLAR_CACHE
    if _EXEMPLAR_CACHE is not None:
        return _EXEMPLAR_CACHE

    labels: list[IntentLabel] = []
    texts: list[str] = []
    for label, seeds in _SEED_EXEMPLARS.items():
        for s in seeds:
            labels.append(label)
            texts.append(s)

    matrix = _encoder()(texts)  # (N, D) L2-normalized
    _EXEMPLAR_CACHE = (tuple(labels), matrix.astype(np.float32))
    return _EXEMPLAR_CACHE


# ---------------------------------------------------------------------------
# Keyword priors
# ---------------------------------------------------------------------------

def _keyword_scores(q_lower: str) -> dict[IntentLabel, float]:
    """Return a sparse {label: score in [0,1]} from keyword heuristics."""
    scores: dict[IntentLabel, float] = {}

    def bump(label: IntentLabel, amount: float) -> None:
        scores[label] = min(1.0, scores.get(label, 0.0) + amount)

    # COMPARE: comparison keyword table
    for kw in COMPARISON_KEYWORDS:
        if kw in q_lower:
            bump(IntentLabel.COMPARE, 0.9)
            break

    # RESET: reset keyword table
    for kw in RESET_KEYWORDS:
        if kw in q_lower:
            bump(IntentLabel.RESET, 0.95)
            break

    # MEMORY_REFERENCE: "as we discussed", "earlier you said", "remember when"
    for phrase in (
        "as we discussed", "we discussed", "earlier you said", "you said earlier",
        "remember when", "remember that", "going back to what",
        "previously", "last time",
    ):
        if phrase in q_lower:
            bump(IntentLabel.MEMORY_REFERENCE, 0.7)
            break

    # CONTINUE: very short follow-ups
    for phrase in ("go on", "continue", "tell me more", "and then", "keep going", "more"):
        if phrase in q_lower:
            bump(IntentLabel.CONTINUE, 0.6)
            break

    # SUMMARIZE
    for phrase in ("summarize", "summary", "tldr", "tl;dr", "in short", "in brief"):
        if phrase in q_lower:
            bump(IntentLabel.SUMMARIZE, 0.8)
            break

    # PLANNING
    for phrase in (
        "how should i", "how do i build", "plan", "roadmap", "design a",
        "architect", "steps to", "implementation plan",
    ):
        if phrase in q_lower:
            bump(IntentLabel.PLANNING, 0.6)
            break

    # CLARIFY (from the user — meta-clarify of Orion)
    for phrase in ("what do you mean", "clarify", "be more specific", "rephrase"):
        if phrase in q_lower:
            bump(IntentLabel.CLARIFY, 0.7)
            break

    # TROUBLESHOOT
    for phrase in (
        "error", "exception", "stack trace", "broken", "doesn't work",
        "does not work", "fails", "failing", "bug", "fix", "debug",
        "crash", "crashes",
    ):
        if phrase in q_lower:
            bump(IntentLabel.TROUBLESHOOT, 0.7)
            break

    # META
    for phrase in (
        "what can you do", "who are you", "what model are you",
        "how do you work", "your capabilities",
    ):
        if phrase in q_lower:
            bump(IntentLabel.META, 0.8)
            break

    # RETRIEVAL
    for phrase in ("find the", "look up", "search for", "show me docs", "references for"):
        if phrase in q_lower:
            bump(IntentLabel.RETRIEVAL, 0.6)
            break

    # Topic-switch keywords nudge MEMORY_REFERENCE / CONTINUE
    for kw in TOPIC_SWITCH_KEYWORDS:
        if kw in q_lower:
            bump(IntentLabel.MEMORY_REFERENCE, 0.5)
            break

    return scores


# ---------------------------------------------------------------------------
# Semantic similarity
# ---------------------------------------------------------------------------

def _semantic_scores(query: str) -> dict[IntentLabel, float]:
    """
    Encode the query and compute max-cosine to each label's exemplars.

    Returns {label: score in [-1, 1]} but clipped to [0, 1] for fusion.
    """
    labels, matrix = _exemplar_matrix()
    q_vec = _encoder()([query]).astype(np.float32)  # (1, D)
    # Cosine == inner product on normalized vectors.
    sims = (q_vec @ matrix.T).ravel()               # (N,)

    out: dict[IntentLabel, float] = {}
    for label, sim in zip(labels, sims, strict=True):
        sim = float(max(0.0, sim))
        if sim > out.get(label, 0.0):
            out[label] = sim
    return out


# ---------------------------------------------------------------------------
# Emotion inference
# ---------------------------------------------------------------------------

def _detect_emotion(q_lower: str) -> Emotion:
    # Highest-priority emotions first.
    for emo in (Emotion.FRUSTRATED, Emotion.URGENT, Emotion.CONFUSED,
                Emotion.CURIOUS, Emotion.POSITIVE):
        for term in _EMOTION_LEXICON[emo]:
            if term in q_lower:
                return emo
    return Emotion.NEUTRAL


# ---------------------------------------------------------------------------
# Reset-prefix utility (preserved from legacy intent.py)
# ---------------------------------------------------------------------------

def _strip_reset_prefix(query: str, matched_kw: str) -> str:
    q_lower = query.lower()
    idx = q_lower.find(matched_kw)
    if idx < 0:
        return ""
    tail = query[idx + len(matched_kw):]
    return tail.lstrip(" ,.;:!?-").strip()


def _matched_reset_kw(q_lower: str) -> str | None:
    for kw in RESET_KEYWORDS:
        if kw in q_lower:
            return kw
    return None


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

_KW_WEIGHT = 0.6
_SEM_WEIGHT = 0.4
# Minimum fused score to accept a non-default label.
_MIN_ACCEPT = 0.25
# Below this confidence, mark requires_clarification.
_MIN_CONFIDENT = 0.45


def _fuse(
    kw: dict[IntentLabel, float],
    sem: dict[IntentLabel, float],
) -> tuple[IntentLabel, float, list[tuple[IntentLabel, float]]]:
    """Return (top_label, confidence, ranked_list)."""
    all_labels = set(kw) | set(sem)
    if not all_labels:
        return IntentLabel.EXPLAIN, 0.0, []

    fused = {
        lbl: _KW_WEIGHT * kw.get(lbl, 0.0) + _SEM_WEIGHT * sem.get(lbl, 0.0)
        for lbl in all_labels
    }
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
    top, top_score = ranked[0]
    if top_score < _MIN_ACCEPT:
        return IntentLabel.EXPLAIN, top_score, ranked
    return top, top_score, ranked


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify(query: str, *, semantic: bool = True) -> IntentResult:
    """
    Classify a user query into a structured IntentResult.

    Parameters
    ----------
    query : str
        Raw user input.
    semantic : bool
        When False, skip the embedding step. Useful for cold-path tests
        and offline environments. Hard-rule + keyword scoring still run.
    """
    if not query or not query.strip():
        return IntentResult(
            primary_intent=IntentLabel.EXPLAIN,
            confidence=0.0,
            reasoning_mode=ReasoningMode.STRICT_GROUNDED,
            requires_retrieval=False,
            requires_clarification=True,
        )

    q = query.strip()
    q_lower = q.lower()

    # --- 1. Hard rules -----------------------------------------------------
    matched_reset = _matched_reset_kw(q_lower)
    if matched_reset is not None:
        remainder = _strip_reset_prefix(q, matched_reset) or None
        return IntentResult(
            primary_intent=IntentLabel.RESET,
            confidence=0.95,
            reasoning_mode=ReasoningMode.STRICT_GROUNDED,
            requires_retrieval=False,
            requires_memory=False,
            remainder=remainder,
        )

    # --- 2. Keyword priors -------------------------------------------------
    kw_scores = _keyword_scores(q_lower)

    # --- 3. Semantic similarity -------------------------------------------
    sem_scores: dict[IntentLabel, float] = {}
    if semantic:
        try:
            sem_scores = _semantic_scores(q)
        except Exception:  # noqa: BLE001
            # Embedder unavailable (offline / cold). Fall back gracefully.
            sem_scores = {}

    # --- 4. Fuse -----------------------------------------------------------
    top, confidence, ranked = _fuse(kw_scores, sem_scores)

    secondary = tuple(
        lbl for lbl, sc in ranked[1:4]
        if sc >= _MIN_ACCEPT and lbl is not top
    )

    # --- 5. Auxiliary fields ----------------------------------------------
    emotion = _detect_emotion(q_lower)
    topic = extract_topic(q)
    topic_candidates: tuple[str, ...] = (topic,) if topic else ()

    reasoning_mode = _INTENT_MODE.get(top, ReasoningMode.STRICT_GROUNDED)

    # Memory needed when user references the past or asks to continue.
    requires_memory = top in (
        IntentLabel.CONTINUE,
        IntentLabel.MEMORY_REFERENCE,
        IntentLabel.SUMMARIZE,
        IntentLabel.CLARIFY,
    )

    # Retrieval needed for everything except pure-meta, reset, emotional vent.
    requires_retrieval = top not in (
        IntentLabel.META,
        IntentLabel.RESET,
        IntentLabel.EMOTIONAL,
    )

    requires_clarification = confidence < _MIN_CONFIDENT and top is not IntentLabel.EXPLAIN

    return IntentResult(
        primary_intent=top,
        secondary_intents=secondary,
        emotion=emotion,
        tone="neutral" if emotion is Emotion.NEUTRAL else emotion.value,
        confidence=round(float(confidence), 4),
        reasoning_mode=reasoning_mode,
        requires_retrieval=requires_retrieval,
        requires_memory=requires_memory,
        requires_clarification=requires_clarification,
        topic_candidates=topic_candidates,
        metadata={
            "keyword_scores": {k.value: round(v, 4) for k, v in kw_scores.items()},
            "semantic_scores": {k.value: round(v, 4) for k, v in sem_scores.items()},
        },
    )


# ---------------------------------------------------------------------------
# Conversation-mode inference (lightweight, used by state manager)
# ---------------------------------------------------------------------------

def mode_for_intent(intent: IntentLabel) -> ConversationMode:
    if intent in (IntentLabel.COMPARE,):
        return ConversationMode.COMPARATIVE
    if intent in (IntentLabel.PLANNING,):
        return ConversationMode.RESEARCH
    if intent in (IntentLabel.EXPLAIN, IntentLabel.CLARIFY):
        return ConversationMode.TUTORING
    if intent in (IntentLabel.TROUBLESHOOT, IntentLabel.RETRIEVAL):
        return ConversationMode.TECHNICAL
    if intent in (IntentLabel.EMOTIONAL, IntentLabel.META):
        return ConversationMode.CASUAL
    return ConversationMode.TECHNICAL


__all__ = [
    "classify",
    "mode_for_intent",
    "set_encoder",
]
