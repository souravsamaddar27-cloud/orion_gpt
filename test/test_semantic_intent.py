"""
Tests for the Semantic Intent Engine (Phase 1).

We stub out the embedder to keep tests fast and deterministic. The hybrid
fusion already pulls strong keyword signal, so a constant embedder still
exercises the full pipeline.
"""

from __future__ import annotations

import numpy as np
import pytest

from core import semantic_intent
from core.contracts import Emotion, IntentLabel, ReasoningMode
from core.intent import Classification, Intent, classify as legacy_classify


@pytest.fixture(autouse=True)
def _stub_encoder():
    """Avoid loading the real embedding model in unit tests."""
    rng = np.random.default_rng(0)

    def fake_encoder(texts):
        # Deterministic but query-dependent vectors so similarities are not
        # all identical (would break the top-1 pick).
        out = np.stack([
            rng.standard_normal(32).astype("float32")
            if not t else _hashed_vec(t)
            for t in texts
        ])
        # L2-normalize
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out / norms

    semantic_intent.set_encoder(fake_encoder)
    yield
    semantic_intent.set_encoder(None)


def _hashed_vec(text: str) -> np.ndarray:
    v = np.zeros(32, dtype="float32")
    for i, ch in enumerate(text.lower()):
        v[i % 32] += ord(ch) % 17
    return v


def test_empty_query_requires_clarification():
    r = semantic_intent.classify("")
    assert r.primary_intent is IntentLabel.EXPLAIN
    assert r.requires_clarification
    assert not r.requires_retrieval


def test_reset_keyword_routes_to_reset_intent():
    r = semantic_intent.classify("forget that, now tell me about identity")
    assert r.primary_intent is IntentLabel.RESET
    assert r.remainder is not None
    assert "identity" in r.remainder.lower()


def test_comparison_keyword_routes_to_compare():
    r = semantic_intent.classify("compare orion vs smartsync")
    assert r.primary_intent is IntentLabel.COMPARE
    assert r.reasoning_mode is ReasoningMode.DELIBERATIVE


def test_troubleshoot_intent_detected_by_keywords():
    r = semantic_intent.classify("I am getting an error when running the build")
    assert r.primary_intent is IntentLabel.TROUBLESHOOT
    assert r.reasoning_mode is ReasoningMode.STRICT_GROUNDED


def test_emotion_frustration_detected():
    r = semantic_intent.classify("this is so frustrating, nothing works")
    assert r.emotion is Emotion.FRUSTRATED


def test_continue_intent_short_followup():
    r = semantic_intent.classify("go on")
    assert r.primary_intent is IntentLabel.CONTINUE
    assert r.requires_memory


def test_summarize_intent():
    r = semantic_intent.classify("summarize this for me please")
    assert r.primary_intent is IntentLabel.SUMMARIZE


def test_planning_intent_uses_deliberative_mode():
    r = semantic_intent.classify("how should I architect the memory subsystem")
    assert r.primary_intent is IntentLabel.PLANNING
    assert r.reasoning_mode is ReasoningMode.DELIBERATIVE


def test_legacy_shim_maps_reset_correctly():
    cls: Classification = legacy_classify("clear context")
    assert cls.intent is Intent.RESET_CONTEXT
    assert cls.semantic is not None
    assert cls.semantic.primary_intent is IntentLabel.RESET


def test_legacy_shim_maps_compare_to_blocked():
    cls = legacy_classify("difference between A and B")
    assert cls.intent is Intent.BLOCKED_INTENT
    assert cls.semantic.primary_intent is IntentLabel.COMPARE


def test_legacy_shim_default_to_explain():
    cls = legacy_classify("what is orion")
    assert cls.intent is Intent.ORION_EXPLAIN


def test_topic_candidates_populated_from_known_domain():
    r = semantic_intent.classify("explain orion identity")
    assert "identity" in r.topic_candidates or "orion" in r.topic_candidates
