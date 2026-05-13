"""
Tests for the Conversation State Manager (Phase 2).
"""

from __future__ import annotations

from core.contracts import (
    ConversationMode,
    ConversationState,
    Emotion,
    IntentLabel,
    IntentResult,
)
from core.state import ConversationStateManager


def _intent(
    label: IntentLabel = IntentLabel.EXPLAIN,
    *,
    emotion: Emotion = Emotion.NEUTRAL,
    requires_clarification: bool = False,
    confidence: float = 0.8,
) -> IntentResult:
    return IntentResult(
        primary_intent=label,
        emotion=emotion,
        requires_clarification=requires_clarification,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_initial_state_is_clean():
    mgr = ConversationStateManager()
    s = mgr.initial()
    assert s.turn_count == 0
    assert s.emotion_state is Emotion.NEUTRAL
    assert s.active_topic is None
    assert s.active_goal is None
    assert s.intent_stack == ()
    assert not s.clarification_pending


# ---------------------------------------------------------------------------
# Topic + turn count
# ---------------------------------------------------------------------------

def test_topic_flows_through_and_turn_increments():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(), topic="identity")
    assert s.active_topic == "identity"
    assert s.turn_count == 1

    s2 = mgr.update(s, _intent(), topic="identity")
    assert s2.turn_count == 2


# ---------------------------------------------------------------------------
# Mode hysteresis
# ---------------------------------------------------------------------------

def test_first_turn_adopts_mode_immediately():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(IntentLabel.PLANNING), topic="orion")
    # PLANNING -> RESEARCH per mode_for_intent table
    assert s.conversation_mode is ConversationMode.RESEARCH


def test_mode_does_not_flip_on_single_off_turn():
    mgr = ConversationStateManager(mode_hysteresis=2)
    s = mgr.update(mgr.initial(), _intent(IntentLabel.PLANNING), topic="orion")
    # One META turn (CASUAL) shouldn't flip mode away from RESEARCH.
    s2 = mgr.update(s, _intent(IntentLabel.META), topic="orion")
    assert s2.conversation_mode is ConversationMode.RESEARCH


def test_mode_flips_after_two_consecutive_agreeing_turns():
    mgr = ConversationStateManager(mode_hysteresis=2)
    s = mgr.update(mgr.initial(), _intent(IntentLabel.PLANNING), topic="orion")
    s2 = mgr.update(s, _intent(IntentLabel.META), topic="orion")
    s3 = mgr.update(s2, _intent(IntentLabel.META), topic="orion")
    assert s3.conversation_mode is ConversationMode.CASUAL


# ---------------------------------------------------------------------------
# Emotion smoothing
# ---------------------------------------------------------------------------

def test_negative_emotion_persists_through_neutral_turn():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(emotion=Emotion.FRUSTRATED), topic="x")
    assert s.emotion_state is Emotion.FRUSTRATED
    s2 = mgr.update(s, _intent(emotion=Emotion.NEUTRAL), topic="x")
    # Frustration is sticky across a neutral turn.
    assert s2.emotion_state is Emotion.FRUSTRATED


def test_positive_emotion_clears_frustration():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(emotion=Emotion.FRUSTRATED), topic="x")
    s2 = mgr.update(s, _intent(emotion=Emotion.POSITIVE), topic="x")
    assert s2.emotion_state is Emotion.POSITIVE


# ---------------------------------------------------------------------------
# Intent stack
# ---------------------------------------------------------------------------

def test_intent_stack_is_newest_first_and_bounded():
    mgr = ConversationStateManager(intent_stack_max=3)
    s = mgr.initial()
    for label in (IntentLabel.EXPLAIN, IntentLabel.TROUBLESHOOT,
                  IntentLabel.PLANNING, IntentLabel.SUMMARIZE):
        s = mgr.update(s, _intent(label), topic="x")
    assert s.intent_stack[0] is IntentLabel.SUMMARIZE
    assert len(s.intent_stack) == 3


# ---------------------------------------------------------------------------
# Clarification handshake
# ---------------------------------------------------------------------------

def test_clarification_set_then_cleared_on_next_turn():
    mgr = ConversationStateManager()
    s = mgr.update(
        mgr.initial(),
        _intent(IntentLabel.EXPLAIN, requires_clarification=True),
        topic="x",
    )
    assert s.clarification_pending

    # Next turn — whatever the user types, the flag clears (it was their answer).
    s2 = mgr.update(s, _intent(IntentLabel.EXPLAIN), topic="x")
    assert not s2.clarification_pending


def test_clarification_ignored_for_trivial_intents():
    mgr = ConversationStateManager()
    s = mgr.update(
        mgr.initial(),
        _intent(IntentLabel.CONTINUE, requires_clarification=True),
        topic="x",
    )
    assert not s.clarification_pending


# ---------------------------------------------------------------------------
# Active goal
# ---------------------------------------------------------------------------

def test_planning_intent_sets_goal_with_topic():
    mgr = ConversationStateManager()
    s = mgr.update(
        mgr.initial(),
        _intent(IntentLabel.PLANNING),
        topic="memory",
    )
    assert s.active_goal == "planning: memory"


def test_goal_drops_when_topic_changes():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(IntentLabel.PLANNING), topic="memory")
    s2 = mgr.update(s, _intent(IntentLabel.EXPLAIN), topic="identity")
    assert s2.active_goal is None


def test_goal_preserved_for_frustrated_user_without_new_goal():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(IntentLabel.PLANNING), topic="memory")
    s2 = mgr.update(
        s,
        _intent(IntentLabel.EXPLAIN, emotion=Emotion.FRUSTRATED),
        topic="memory",
    )
    # Same topic, non-goal-bearing intent, frustrated -> keep prior goal.
    assert s2.active_goal == "planning: memory"


# ---------------------------------------------------------------------------
# Session stage
# ---------------------------------------------------------------------------

def test_session_stage_active_by_default():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(), topic="x")
    assert s.session_stage == "active"


def test_session_stage_stale_when_topic_is_stale():
    mgr = ConversationStateManager()
    s = mgr.update(mgr.initial(), _intent(), topic="x", is_stale=True)
    assert s.session_stage == "stale"


def test_reset_wipes_state_and_marks_stage():
    mgr = ConversationStateManager()
    prev = ConversationState(
        active_topic="x",
        active_goal="planning: x",
        emotion_state=Emotion.FRUSTRATED,
        turn_count=5,
    )
    s = mgr.update(prev, _intent(IntentLabel.RESET), topic=None, is_reset=True)
    assert s.active_topic is None
    assert s.active_goal is None
    assert s.emotion_state is Emotion.NEUTRAL
    assert s.turn_count == 0
    assert s.session_stage == "reset"
