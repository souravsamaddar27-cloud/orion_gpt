"""
Conversation State Manager — Phase 2.

Owns the *active cognition state* of a conversation: what the user is focused
on, how they feel, whether Orion is mid-clarification, which way the mode is
trending. Distinct from memory (long-term storage) and intent (per-query).

Pure functional updates: ``update(prev, ...) -> new`` returns a fresh frozen
:class:`ConversationState`. No I/O, no LLM, no DB.

Slots into the pipeline as:

    classify(query) -> IntentResult
    state = ConversationStateManager.update(prev_state, intent, topic, ...)
    ... planner / retrieval / prompt build read `state` ...
"""

from __future__ import annotations

from dataclasses import replace

from core.contracts import (
    ConversationMode,
    ConversationState,
    Emotion,
    IntentLabel,
    IntentResult,
)
from core.semantic_intent import mode_for_intent


# How many turns must agree on a new mode before we switch.
# 1 = no hysteresis (switch immediately). 2 = wait for confirmation.
_MODE_HYSTERESIS = 2

# Cap on intent_stack length (newest-first).
_INTENT_STACK_MAX = 5

# Intents that are too lightweight to trigger a clarification request even
# when the engine's confidence is low.
_NON_CLARIFIABLE_INTENTS: frozenset[IntentLabel] = frozenset({
    IntentLabel.RESET,
    IntentLabel.CONTINUE,
    IntentLabel.EMOTIONAL,
    IntentLabel.META,
})

# Intents that imply a multi-turn goal worth tracking.
_GOAL_BEARING_INTENTS: frozenset[IntentLabel] = frozenset({
    IntentLabel.PLANNING,
    IntentLabel.TROUBLESHOOT,
    IntentLabel.COMPARE,
})


class ConversationStateManager:
    """Pure state-derivation helper. Stateless across calls."""

    def __init__(
        self,
        *,
        mode_hysteresis: int = _MODE_HYSTERESIS,
        intent_stack_max: int = _INTENT_STACK_MAX,
    ) -> None:
        self._mode_hysteresis = max(1, mode_hysteresis)
        self._stack_max = max(1, intent_stack_max)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def initial(self) -> ConversationState:
        """Fresh state for a new session."""
        return ConversationState()

    # ------------------------------------------------------------------
    # Per-turn update
    # ------------------------------------------------------------------

    def update(
        self,
        prev: ConversationState,
        intent: IntentResult,
        topic: str | None,
        *,
        is_stale: bool = False,
        is_reset: bool = False,
    ) -> ConversationState:
        """Compute the new ConversationState for this turn.

        Parameters
        ----------
        prev : ConversationState
            State coming out of the previous turn (use :meth:`initial`
            for the first turn).
        intent : IntentResult
            Output of the Semantic Intent Engine for this turn.
        topic : str | None
            Resolved topic for this turn (already computed by the
            orchestrator via TopicMemory).
        is_stale : bool
            Topic-staleness flag (from :py:meth:`TopicMemory.is_stale`).
        is_reset : bool
            True when this turn is a RESET_CONTEXT turn.
        """
        if is_reset:
            # Reset wipes everything except the per-session turn counter,
            # which we also zero — consistent with "fresh start".
            return ConversationState(session_stage="reset")

        # --- Intent stack (newest-first, capped) --------------------------
        new_stack = (intent.primary_intent, *prev.intent_stack)[: self._stack_max]

        # --- Conversation mode (with hysteresis) --------------------------
        proposed_mode = mode_for_intent(intent.primary_intent)
        new_mode = self._smooth_mode(prev, new_stack, proposed_mode)

        # --- Emotion (sticky negative, clears on positive) ----------------
        new_emotion = self._smooth_emotion(prev.emotion_state, intent.emotion)

        # --- Active goal --------------------------------------------------
        new_goal = self._derive_goal(prev, intent, topic, new_emotion)

        # --- Clarification handshake -------------------------------------
        new_clarif = self._update_clarification(prev, intent)

        # --- Session stage ------------------------------------------------
        session_stage = "stale" if is_stale else "active"

        return ConversationState(
            active_topic=topic,
            active_goal=new_goal,
            conversation_mode=new_mode,
            emotion_state=new_emotion,
            intent_stack=new_stack,
            clarification_pending=new_clarif,
            session_stage=session_stage,
            turn_count=prev.turn_count + 1,
        )

    # ------------------------------------------------------------------
    # Sub-rules
    # ------------------------------------------------------------------

    def _smooth_mode(
        self,
        prev: ConversationState,
        new_stack: tuple[IntentLabel, ...],
        proposed: ConversationMode,
    ) -> ConversationMode:
        """
        Mode hysteresis. Switch only when the most-recent N intents all
        map to the same non-current mode.

        First turn (turn_count == 0) -> adopt proposed directly so we
        don't waste a turn on the default TECHNICAL mode.
        """
        if prev.turn_count == 0:
            return proposed
        if proposed is prev.conversation_mode:
            return prev.conversation_mode

        # Look at the last `hysteresis` intents in the stack (newest-first).
        recent = new_stack[: self._mode_hysteresis]
        if len(recent) < self._mode_hysteresis:
            return prev.conversation_mode
        if all(mode_for_intent(i) is proposed for i in recent):
            return proposed
        return prev.conversation_mode

    @staticmethod
    def _smooth_emotion(prev: Emotion, current: Emotion) -> Emotion:
        """
        Sticky-negative emotion smoothing:

        * Clearly POSITIVE turn wipes any prior negative state.
        * NEUTRAL turn preserves prior emotion (frustration doesn't
          evaporate just because the next message is calm).
        * Any non-neutral current emotion replaces the previous one.
        """
        if current is Emotion.POSITIVE:
            return Emotion.POSITIVE
        if current is Emotion.NEUTRAL:
            return prev
        return current

    @staticmethod
    def _derive_goal(
        prev: ConversationState,
        intent: IntentResult,
        topic: str | None,
        emotion: Emotion,
    ) -> str | None:
        """
        Heuristic multi-turn goal tracker.

        Rules:
          * Intent is goal-bearing (PLANNING/TROUBLESHOOT/COMPARE) and
            we have a topic -> set goal = "<intent>: <topic>".
          * Same topic + same goal-bearing intent -> keep goal.
          * Topic changes -> drop previous goal (carrying it forward
            across topics produces false continuity).
          * Frustrated user + no current goal -> keep prev goal so we
            don't lose the thread under stress.
        """
        prev_goal = prev.active_goal
        prev_topic = prev.active_topic

        if intent.primary_intent in _GOAL_BEARING_INTENTS and topic:
            return f"{intent.primary_intent.value}: {topic}"

        # Topic changed -> drop stale goal.
        if topic and prev_topic and topic != prev_topic:
            return None

        # Emotional turns: preserve prior goal to maintain continuity.
        if emotion in (Emotion.FRUSTRATED, Emotion.CONFUSED, Emotion.URGENT):
            return prev_goal

        # Default: carry forward whatever was there.
        return prev_goal

    @staticmethod
    def _update_clarification(
        prev: ConversationState,
        intent: IntentResult,
    ) -> bool:
        """
        Two-step handshake:

        * If a clarification was pending, this turn's input *is* the
          answer -> clear the flag.
        * Otherwise set the flag iff intent says we need clarification
          AND the intent is meaningful (not RESET/CONTINUE/EMOTIONAL/META).
        """
        if prev.clarification_pending:
            return False
        if intent.primary_intent in _NON_CLARIFIABLE_INTENTS:
            return False
        return bool(intent.requires_clarification)


__all__ = ["ConversationStateManager"]
