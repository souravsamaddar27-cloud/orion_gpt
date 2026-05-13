"""
Tests for the memory subsystem (Phase 3).

Uses an isolated tmp_path DB so we never touch the real data/memory.db.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from core.contracts import (
    Emotion,
    IntentLabel,
    IntentResult,
    MemoryItem,
    MemoryType,
)
from core.memory import (
    EpisodicMemoryStore,
    MemoryOrchestrator,
    ProceduralMemoryStore,
    SemanticMemoryStore,
    SessionMemoryStore,
    salience_score,
)


@pytest.fixture()
def orch(tmp_path: Path) -> MemoryOrchestrator:
    db = tmp_path / "memory.db"
    return MemoryOrchestrator(
        session=SessionMemoryStore(),
        episodic=EpisodicMemoryStore(db_path=db),
        semantic=SemanticMemoryStore(db_path=db),
        procedural=ProceduralMemoryStore(db_path=db),
        promote_threshold=0.0,  # always promote so long-term writes happen
    )


def test_salience_pinned_is_one():
    it = MemoryItem(pinned=True)
    assert salience_score(it) == 1.0


def test_salience_deleted_is_zero():
    it = MemoryItem(deleted=True, importance=1.0)
    assert salience_score(it) == 0.0


def test_salience_increases_with_importance():
    low = MemoryItem(importance=0.1)
    high = MemoryItem(importance=0.9)
    assert salience_score(high) > salience_score(low)


def test_classify_procedural_preference():
    intent = IntentResult(primary_intent=IntentLabel.EXPLAIN)
    tier = MemoryOrchestrator.classify("I prefer concise answers", intent)
    assert tier is MemoryType.PROCEDURAL


def test_classify_semantic_fact():
    tier = MemoryOrchestrator.classify("My name is Sam")
    assert tier is MemoryType.SEMANTIC


def test_classify_episodic_default():
    tier = MemoryOrchestrator.classify("we deployed the new index today")
    assert tier is MemoryType.EPISODIC


def test_remember_writes_to_session_and_longterm(orch: MemoryOrchestrator):
    item = orch.remember(
        "I prefer short answers",
        session_id="sess-1",
        intent=IntentResult(primary_intent=IntentLabel.EXPLAIN, confidence=0.9),
    )
    assert item.content.startswith("I prefer")
    # Procedural preference -> procedural tier
    proc = orch.procedural.all()
    assert any(p.content == "I prefer short answers" for p in proc)


def test_recall_returns_hits_for_recent_content(orch: MemoryOrchestrator):
    orch.remember("orion uses faiss for vector retrieval",
                  session_id="s", topic="orion")
    orch.remember("the user enjoys coffee", session_id="s")

    hits = orch.recall("orion vector", session_id="s", top_k=3)
    assert hits, "expected at least one hit"
    top = hits[0]
    assert "orion" in top.item.content.lower()


def test_forget_soft_deletes(orch: MemoryOrchestrator):
    item = orch.remember("temporary note", session_id="s")
    assert orch.forget(item.id)
    # Refetched copy must be soft-deleted in whichever tier it lives.
    refreshed = next(
        (it for store in (orch.session, orch.episodic, orch.semantic, orch.procedural)
         for it in store.all(include_deleted=True) if it.id == item.id),
        None,
    )
    assert refreshed is not None
    assert refreshed.deleted


def test_pin_marks_item_permanent(orch: MemoryOrchestrator):
    item = orch.remember("important architectural decision", session_id="s")
    assert orch.pin(item.id)
    refreshed = next(
        (it for store in (orch.session, orch.episodic, orch.semantic, orch.procedural)
         for it in store.all() if it.id == item.id),
        None,
    )
    assert refreshed is not None
    assert refreshed.pinned
    assert salience_score(refreshed) == 1.0


def test_on_reset_clears_only_session(orch: MemoryOrchestrator):
    orch.remember("my name is sam", session_id="s")  # semantic
    orch.remember("we just upgraded", session_id="s")  # episodic
    # Long-term writes happened
    assert orch.semantic.all() or orch.episodic.all()
    long_term_before = len(orch.semantic.all()) + len(orch.episodic.all())

    orch.on_reset("s")
    assert not orch.session.all()
    # Long-term survives
    long_term_after = len(orch.semantic.all()) + len(orch.episodic.all())
    assert long_term_after == long_term_before


def test_extract_signals_boosts_with_emotion():
    sig_neutral = MemoryOrchestrator.extract_signals(
        "x", intent=IntentResult(emotion=Emotion.NEUTRAL)
    )
    sig_frust = MemoryOrchestrator.extract_signals(
        "x", intent=IntentResult(emotion=Emotion.FRUSTRATED)
    )
    assert sig_frust["emotional_weight"] > sig_neutral["emotional_weight"]
