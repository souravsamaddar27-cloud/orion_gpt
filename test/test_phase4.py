"""
Phase 4 regression suite: intent, memory, enricher, prompt builder, LLM
client, orchestrator.

Offline only. The LLM client and the orchestrator's LLM dependency are
mocked. No real HTTP call, no Ollama required.

Run:
    pytest test/test_phase4.py -v
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from config import settings
from core import orchestrator as orchestrator_mod
from core.intent import Classification, Intent, classify
from core.orchestrator import Orchestrator, Response, Session
from core.output_validator import FALLBACK_MESSAGE, ValidationResult, validate
from core.query_enricher import enrich
from core.topic_memory import (
    ConversationWindow,
    TopicMemory,
    Turn,
    extract_topic,
    filter_turns,
)
from generation import llm_client as llm_client_mod
from generation.llm_client import LLMError, generate, healthcheck
from generation.prompt_builder import SYSTEM_INSTRUCTIONS, Prompt, build_prompt
from retrieval.retriever import RetrievedChunk


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            score=0.9,
            rank=0,
            row_id=0,
            text="Orion is a platform service that centralizes identity and audit.",
            metadata={"entity_id": "orion:product:orion", "entity_type": "product", "name": "Orion"},
        ),
        RetrievedChunk(
            score=0.8,
            rank=1,
            row_id=1,
            text="Clinical sessions bind every device interaction to a bounded episode.",
            metadata={
                "entity_id": "orion:data_concept:clinical_session",
                "entity_type": "data_concept",
                "name": "Clinical Session",
            },
        ),
    ]


@pytest.fixture
def canned_answer() -> str:
    return "Orion centralizes identity and audit [Source: orion:product:orion]."


@pytest.fixture
def patch_generate(monkeypatch, canned_answer: str):
    """Patch core.orchestrator.generate to return a fixed string."""
    calls: list[list[dict]] = []

    def fake_generate(messages: list[dict]) -> str:
        calls.append(messages)
        return canned_answer

    monkeypatch.setattr(orchestrator_mod, "generate", fake_generate)
    return calls


# ---------------------------------------------------------------------------
# Intent
# ---------------------------------------------------------------------------

class TestIntent:
    def test_orion_explain_default(self):
        assert classify("how does authorization work").intent is Intent.ORION_EXPLAIN

    def test_blocked_intent_on_comparison(self):
        c = classify("compare orion to batch etl")
        assert c.intent is Intent.BLOCKED_INTENT
        assert c.remainder is None

    @pytest.mark.parametrize("q", [
        "compare them",
        "what is the difference between a and b",
        "how does it differ from postgres",
        "better than mongo?",
    ])
    def test_blocked_variants(self, q):
        assert classify(q).intent is Intent.BLOCKED_INTENT

    def test_reset_without_remainder(self):
        c = classify("reset")
        assert c.intent is Intent.RESET_CONTEXT
        assert c.remainder is None

    def test_reset_with_remainder(self):
        c = classify("forget that, tell me about sessions")
        assert c.intent is Intent.RESET_CONTEXT
        assert c.remainder == "tell me about sessions"

    def test_reset_takes_precedence_over_comparison(self):
        """Order matters: 'forget that, compare X to Y' -> RESET, not BLOCKED."""
        c = classify("forget that, compare X to Y")
        assert c.intent is Intent.RESET_CONTEXT

    def test_empty_query_is_explain(self):
        assert classify("").intent is Intent.ORION_EXPLAIN
        assert classify("   ").intent is Intent.ORION_EXPLAIN

    def test_case_insensitive(self):
        assert classify("FORGET THAT").intent is Intent.RESET_CONTEXT
        assert classify("COMPARE Orion").intent is Intent.BLOCKED_INTENT

    def test_classification_is_frozen(self):
        c = classify("anything")
        with pytest.raises(FrozenInstanceError):
            c.intent = Intent.BLOCKED_INTENT  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TopicMemory
# ---------------------------------------------------------------------------

class TestTopicMemory:
    def test_empty_defaults(self):
        m = TopicMemory()
        assert m.current_topic is None
        assert m.turn_count == 0
        assert m.last_intent is None
        assert m.source == "none"

    def test_update_sets_all_fields(self):
        m = TopicMemory().update(topic="ingestion", intent="ORION_EXPLAIN", source="explicit")
        assert m.current_topic == "ingestion"
        assert m.turn_count == 1
        assert m.last_intent == "ORION_EXPLAIN"
        assert m.source == "explicit"

    def test_turn_count_increments_on_same_topic(self):
        m = TopicMemory(current_topic="ingestion", turn_count=2, last_intent="X", source="explicit")
        m2 = m.update(topic="ingestion", intent="ORION_EXPLAIN", source="inherited")
        assert m2.turn_count == 3

    def test_turn_count_resets_on_topic_shift(self):
        m = TopicMemory(current_topic="ingestion", turn_count=5, last_intent="X", source="explicit")
        m2 = m.update(topic="analytics", intent="ORION_EXPLAIN", source="explicit")
        assert m2.current_topic == "analytics"
        assert m2.turn_count == 1

    def test_reset_yields_empty(self):
        m = TopicMemory(current_topic="x", turn_count=3, last_intent="Y", source="explicit")
        assert m.reset() == TopicMemory()

    def test_is_stale(self):
        limit = settings.TOPIC_STALE_WARN_AFTER
        m = TopicMemory(current_topic="x", turn_count=limit, last_intent="Y", source="explicit")
        assert m.is_stale() is False
        m2 = TopicMemory(current_topic="x", turn_count=limit + 1, last_intent="Y", source="explicit")
        assert m2.is_stale() is True

    def test_memory_is_frozen(self):
        m = TopicMemory()
        with pytest.raises(FrozenInstanceError):
            m.current_topic = "y"  # type: ignore[misc]

    def test_topic_history_tracks_changes(self):
        m = TopicMemory()
        m = m.update(topic="ingestion", intent="ORION_EXPLAIN", source="explicit")
        m = m.update(topic="audit", intent="ORION_EXPLAIN", source="explicit")
        assert m.topic_history == ("audit", "ingestion")
        assert m.previous_topic == "ingestion"

    def test_topic_history_caps_at_size(self):
        m = TopicMemory()
        for t in ["a", "b", "c", "d"]:
            m = m.update(topic=t, intent="X", source="explicit")
        # TOPIC_HISTORY_SIZE is 3, so oldest ('a') is evicted
        assert len(m.topic_history) == settings.TOPIC_HISTORY_SIZE
        assert m.topic_history == ("d", "c", "b")

    def test_consecutive_duplicates_not_pushed(self):
        m = TopicMemory()
        m = m.update(topic="ingestion", intent="X", source="explicit")
        m = m.update(topic="ingestion", intent="X", source="inherited")
        m = m.update(topic="ingestion", intent="X", source="inherited")
        assert m.topic_history == ("ingestion",)

    def test_previous_topic_none_with_single_topic(self):
        m = TopicMemory().update(topic="ingestion", intent="X", source="explicit")
        assert m.previous_topic is None
        assert m.has_topic_history is False

    def test_has_topic_history(self):
        m = TopicMemory()
        m = m.update(topic="ingestion", intent="X", source="explicit")
        m = m.update(topic="audit", intent="X", source="explicit")
        assert m.has_topic_history is True


class TestConversationWindow:
    def test_default_size(self):
        w = ConversationWindow()
        assert len(w) == 0

    def test_rejects_nonpositive_size(self):
        with pytest.raises(ValueError):
            ConversationWindow(maxlen=0)
        with pytest.raises(ValueError):
            ConversationWindow(maxlen=-1)

    def test_append_and_snapshot(self):
        w = ConversationWindow(maxlen=2)
        w.append("q1", "a1")
        w.append("q2", "a2")
        turns = w.turns()
        assert [t.user for t in turns] == ["q1", "q2"]
        assert all(isinstance(t, Turn) for t in turns)

    def test_bounded_eviction(self):
        w = ConversationWindow(maxlen=2)
        w.append("q1", "a1")
        w.append("q2", "a2")
        w.append("q3", "a3")
        assert [t.user for t in w.turns()] == ["q2", "q3"]

    def test_clear(self):
        w = ConversationWindow(maxlen=3)
        w.append("q", "a")
        w.clear()
        assert len(w) == 0

    def test_recent_turns_returns_last_n(self):
        w = ConversationWindow(maxlen=6)
        for i in range(6):
            w.append(f"q{i}", f"a{i}")
        recent = w.recent_turns(4)
        assert [t.user for t in recent] == ["q2", "q3", "q4", "q5"]

    def test_recent_turns_all_when_fewer_than_n(self):
        w = ConversationWindow(maxlen=6)
        w.append("q0", "a0")
        w.append("q1", "a1")
        recent = w.recent_turns(4)
        assert [t.user for t in recent] == ["q0", "q1"]

    def test_summary_turns_returns_older(self):
        w = ConversationWindow(maxlen=6)
        for i in range(6):
            w.append(f"q{i}", f"a{i}")
        summary = w.summary_turns(4)
        assert [t.user for t in summary] == ["q0", "q1"]

    def test_summary_turns_empty_when_fewer_than_n(self):
        w = ConversationWindow(maxlen=6)
        w.append("q0", "a0")
        assert w.summary_turns(4) == []


# ---------------------------------------------------------------------------
# extract_topic
# ---------------------------------------------------------------------------

class TestExtractTopic:
    def test_single_domain_match(self):
        assert extract_topic("tell me about ingestion") == "ingestion"

    def test_longest_wins(self):
        """'smartsync astra' must beat 'smartsync' via longest-first sort."""
        assert extract_topic("how does smartsync astra handle sessions") == "smartsync astra"

    def test_case_insensitive(self):
        assert extract_topic("TELL ME ABOUT AUTHORIZATION") == "authorization"

    def test_no_match_returns_none(self):
        assert extract_topic("what is the weather like") is None

    def test_empty_query_returns_none(self):
        assert extract_topic("") is None
        assert extract_topic(None) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# filter_turns
# ---------------------------------------------------------------------------

class TestFilterTurns:
    def test_no_topic_returns_all(self):
        turns = [Turn("q1", "a1"), Turn("q2", "a2")]
        assert filter_turns(turns, None) == turns

    def test_empty_turns_returns_empty(self):
        assert filter_turns([], "ingestion") == []

    def test_filters_irrelevant_keeps_recent(self):
        turns = [
            Turn("tell me about ingestion", "ingestion info"),
            Turn("what about audit", "audit info"),
            Turn("how does analytics work", "analytics info"),
            Turn("explain metrics", "metrics info"),
        ]
        result = filter_turns(turns, "ingestion", keep_recent=2)
        # Turn 0 matches "ingestion", turns 2+3 are the last 2
        assert len(result) == 3
        assert result[0].user == "tell me about ingestion"
        assert result[1].user == "how does analytics work"
        assert result[2].user == "explain metrics"

    def test_single_topic_keeps_all(self):
        turns = [
            Turn("tell me about ingestion", "info"),
            Turn("more about ingestion", "more"),
        ]
        result = filter_turns(turns, "ingestion", keep_recent=2)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Query enricher
# ---------------------------------------------------------------------------

class TestQueryEnricher:
    def test_no_topic_returns_unchanged(self):
        assert enrich("how does it scale?", None) == "how does it scale?"

    def test_self_identifying_query_unchanged(self):
        assert enrich("How does ingestion scale?", "ingestion") == "How does ingestion scale?"

    def test_prepends_topic_for_ambiguous_query(self):
        assert enrich("How does it scale?", "ingestion") == "ingestion: How does it scale?"

    def test_empty_query_returns_empty(self):
        assert enrich("", "ingestion") == ""
        assert enrich("   ", "ingestion") == ""

    def test_fallback_topic_used_when_primary_is_none(self):
        assert enrich("How does it scale?", None, fallback_topic="ingestion") == "ingestion: How does it scale?"

    def test_fallback_topic_ignored_when_primary_exists(self):
        assert enrich("How does it scale?", "audit", fallback_topic="ingestion") == "audit: How does it scale?"

    def test_fallback_topic_ignored_when_self_identifying(self):
        assert enrich("How does ingestion scale?", None, fallback_topic="audit") == "How does ingestion scale?"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

class TestPromptBuilder:
    def test_empty_query_raises(self, fake_chunks):
        with pytest.raises(ValueError):
            build_prompt(query="", chunks=fake_chunks)

    def test_two_message_structure(self, fake_chunks):
        p = build_prompt(query="what is orion?", chunks=fake_chunks)
        assert isinstance(p, Prompt)
        assert len(p.messages) == 2
        assert p.messages[0]["role"] == "system"
        assert p.messages[1]["role"] == "user"

    def test_system_contains_rules_and_citations(self, fake_chunks):
        p = build_prompt(query="q", chunks=fake_chunks)
        sys_content = p.messages[0]["content"]
        assert "HARD RULES" in sys_content
        assert "[Source:" in sys_content
        assert "orion:product:orion" in sys_content
        assert SYSTEM_INSTRUCTIONS.splitlines()[0] in sys_content

    def test_user_contains_question(self, fake_chunks):
        p = build_prompt(query="what is orion?", chunks=fake_chunks)
        assert "Question: what is orion?" in p.messages[1]["content"]

    def test_window_injection(self, fake_chunks):
        window = ConversationWindow(maxlen=2)
        window.append("hi", "hello")
        p = build_prompt(query="q", chunks=fake_chunks, window=window)
        user = p.messages[1]["content"]
        assert "Recent conversation:" in user
        assert "Q: hi" in user
        assert "A: hello" in user

    def test_two_tier_history_rendering(self, fake_chunks):
        """Older turns render as summaries, recent turns as full Q/A."""
        window = ConversationWindow(maxlen=6)
        for i in range(6):
            window.append(f"question {i}", f"answer {i}")
        p = build_prompt(query="q", chunks=fake_chunks, window=window)
        user = p.messages[1]["content"]
        # Oldest 2 turns should be summarised
        assert "Previously discussed: question 0" in user
        assert "Previously discussed: question 1" in user
        # Recent 4 turns should be verbatim
        assert "Q: question 2" in user
        assert "A: answer 5" in user

    def test_history_char_cap(self, fake_chunks):
        """Rendered history must respect MAX_HISTORY_CHARS."""
        window = ConversationWindow(maxlen=6)
        long_q = "x" * 500
        long_a = "y" * 500
        for _ in range(6):
            window.append(long_q, long_a)
        p = build_prompt(query="q", chunks=fake_chunks, window=window)
        user = p.messages[1]["content"]
        # The history portion should be capped
        assert p.stats["approx_chars"] < 12_000

    def test_topic_filtering_removes_irrelevant_turns(self, fake_chunks):
        """Passing a topic filters out turns that don't mention it."""
        window = ConversationWindow(maxlen=6)
        window.append("tell me about ingestion", "ingestion info")
        window.append("what about audit", "audit info")
        window.append("explain analytics", "analytics info")
        window.append("more about ingestion", "more ingestion")
        p = build_prompt(query="q", chunks=fake_chunks, window=window, topic="ingestion")
        assert p.stats["turns_filtered"] == 1  # "audit" turn filtered
        user = p.messages[1]["content"]
        assert "audit" not in user

    def test_no_chunks_still_well_formed(self):
        p = build_prompt(query="q", chunks=[])
        assert "(no context retrieved)" in p.messages[0]["content"]
        assert p.stats["chunks_retrieved"] == 0

    def test_stats_populated(self, fake_chunks):
        p = build_prompt(query="q", chunks=fake_chunks)
        assert p.stats["chunks_retrieved"] == 2
        assert p.stats["chunks_kept"] == 2
        assert p.stats["chunks_dropped"] == 0
        assert "approx_chars" in p.stats
        assert "turns_filtered" in p.stats

    def test_is_frozen(self, fake_chunks):
        p = build_prompt(query="q", chunks=fake_chunks)
        with pytest.raises(FrozenInstanceError):
            p.messages = []  # type: ignore[misc]


# ---------------------------------------------------------------------------
# LLM client (mocked)
# ---------------------------------------------------------------------------

class TestLLMClient:
    def _fake_client(self, content: str) -> MagicMock:
        """Build a MagicMock shaped like an openai.OpenAI instance."""
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message)
        resp = SimpleNamespace(choices=[choice])
        client = MagicMock()
        client.chat.completions.create.return_value = resp
        return client

    def test_generate_returns_stripped_content(self, monkeypatch):
        monkeypatch.setattr(llm_client_mod, "_CLIENT", self._fake_client("  hello  "))
        assert generate([{"role": "user", "content": "hi"}]) == "hello"

    def test_empty_messages_raises(self):
        with pytest.raises(LLMError):
            generate([])

    def test_empty_response_raises(self, monkeypatch):
        monkeypatch.setattr(llm_client_mod, "_CLIENT", self._fake_client(""))
        with pytest.raises(LLMError, match="empty"):
            generate([{"role": "user", "content": "hi"}])

    def test_non_transient_error_wraps_as_llmerror(self, monkeypatch):
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("boom")
        monkeypatch.setattr(llm_client_mod, "_CLIENT", client)
        with pytest.raises(LLMError, match="RuntimeError"):
            generate([{"role": "user", "content": "hi"}])

    def test_healthcheck_returns_false_on_failure(self, monkeypatch):
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("boom")
        monkeypatch.setattr(llm_client_mod, "_CLIENT", client)
        assert healthcheck() is False


# ---------------------------------------------------------------------------
# Orchestrator (mocked LLM)
# ---------------------------------------------------------------------------

class TestOrchestrator:
    def test_session_reset_clears_state(self):
        s = Session()
        s.memory = s.memory.update(topic="x", intent="ORION_EXPLAIN", source="explicit")
        s.window.append("q", "a")
        s.reset()
        assert s.memory == TopicMemory()
        assert len(s.window) == 0

    def test_blocked_intent_skips_retrieval(self, patch_generate):
        orch = Orchestrator()
        r = orch.ask("Compare Orion to batch ETL")
        assert r.intent is Intent.BLOCKED_INTENT
        assert r.chunks == []
        assert r.prompt_stats is None
        # LLM must NOT have been called for a blocked intent.
        assert patch_generate == []

    def test_reset_without_remainder_returns_ack(self, patch_generate):
        orch = Orchestrator()
        orch.session.memory = orch.session.memory.update(
            topic="ingestion", intent="ORION_EXPLAIN", source="explicit"
        )
        orch.session.window.append("q", "a")

        r = orch.ask("reset")
        assert r.intent is Intent.RESET_CONTEXT
        assert "cleared" in r.answer.lower()
        assert orch.session.memory == TopicMemory()
        assert len(orch.session.window) == 0
        assert patch_generate == []

    def test_reset_with_remainder_reprocesses(self, patch_generate, canned_answer):
        orch = Orchestrator()
        orch.session.memory = orch.session.memory.update(
            topic="old", intent="ORION_EXPLAIN", source="explicit"
        )

        r = orch.ask("forget that, tell me about authorization")

        # Top-level intent is RESET_CONTEXT (tagged as such), but the answer
        # came from reprocessing the remainder through ORION_EXPLAIN.
        assert r.intent is Intent.RESET_CONTEXT
        assert r.answer == canned_answer
        # The 'old' topic must not survive the reset; new topic came from remainder.
        assert orch.session.memory.current_topic == "authorization"
        assert len(patch_generate) == 1

    def test_explain_full_pipeline(self, patch_generate, canned_answer):
        orch = Orchestrator()
        r = orch.ask("Tell me about ingestion")

        assert r.intent is Intent.ORION_EXPLAIN
        assert r.answer == canned_answer
        assert r.topic == "ingestion"
        assert r.enriched_query == "Tell me about ingestion"  # self-identifying; no prefix
        assert len(r.chunks) > 0
        assert r.prompt_stats is not None
        assert len(patch_generate) == 1
        # Window updated with the turn.
        assert len(orch.session.window) == 1
        assert orch.session.window.turns()[0].user == "Tell me about ingestion"

    def test_followup_inherits_topic_and_enriches(self, patch_generate):
        orch = Orchestrator()
        orch.ask("Tell me about ingestion")
        r = orch.ask("why does it exist?")
        assert r.topic == "ingestion"
        assert r.enriched_query == "ingestion: why does it exist?"

    def test_explicit_topic_overrides_inherited(self, patch_generate):
        orch = Orchestrator()
        orch.ask("Tell me about ingestion")
        r = orch.ask("What about audit?")
        assert r.topic == "audit"
        # New topic resets turn_count to 1.
        assert orch.session.memory.turn_count == 1

    def test_go_back_restores_previous_topic(self, patch_generate):
        orch = Orchestrator()
        orch.ask("Tell me about ingestion")
        orch.ask("What about audit?")
        r = orch.ask("go back to previous topic")
        assert r.topic == "ingestion"
        assert orch.session.memory.current_topic == "ingestion"

    def test_go_back_without_history_stays_on_current(self, patch_generate):
        orch = Orchestrator()
        orch.ask("Tell me about ingestion")
        r = orch.ask("go back")
        # No previous topic exists → inherits current topic
        assert r.topic == "ingestion"

    def test_topic_history_survives_multiple_turns(self, patch_generate):
        orch = Orchestrator()
        orch.ask("Tell me about ingestion")
        orch.ask("What about audit?")
        orch.ask("Now explain authorization")
        assert orch.session.memory.topic_history == ("authorization", "audit", "ingestion")

    def test_llm_failure_surfaces_in_answer(self, monkeypatch):
        """If generate() raises LLMError, the orchestrator returns a readable message."""
        def boom(_messages):
            raise LLMError("ollama not reachable")

        monkeypatch.setattr(orchestrator_mod, "generate", boom)

        orch = Orchestrator()
        r = orch.ask("tell me about ingestion")
        assert r.intent is Intent.ORION_EXPLAIN
        assert "[LLM error]" in r.answer
        assert "ollama not reachable" in r.answer

    def test_response_is_frozen(self, patch_generate):
        orch = Orchestrator()
        r = orch.ask("tell me about ingestion")
        with pytest.raises(FrozenInstanceError):
            r.answer = "modified"  # type: ignore[misc]

    def test_empty_query_returns_placeholder(self):
        orch = Orchestrator()
        r = orch.ask("")
        assert "empty" in r.answer.lower() or r.answer == "(empty query)"


# ---------------------------------------------------------------------------
# Output Validator
# ---------------------------------------------------------------------------

class TestOutputValidator:
    def test_clean_response_passes(self):
        result = validate("Orion provides identity services [Source: orion:product:orion].")
        assert result.valid is True
        assert result.reason is None

    def test_empty_response_fails(self):
        result = validate("")
        assert result.valid is False
        assert result.reason == "empty_response"

    def test_whitespace_only_fails(self):
        result = validate("   ")
        assert result.valid is False
        assert result.reason == "empty_response"

    def test_comparison_language_fails(self):
        result = validate("When you compare Orion to other platforms, it stands out.")
        assert result.valid is False
        assert "comparison_language" in result.reason

    def test_versus_keyword_fails(self):
        result = validate("Orion vs other systems shows clear advantages.")
        assert result.valid is False
        assert "comparison_language" in result.reason

    def test_difference_between_fails(self):
        result = validate("The difference between Orion and legacy systems is significant.")
        assert result.valid is False
        assert "comparison_language" in result.reason

    def test_ungrounded_claim_based_on_training_fails(self):
        result = validate("Based on my training, Orion handles identity well.")
        assert result.valid is False
        assert "ungrounded_claim" in result.reason

    def test_ungrounded_claim_generally_speaking_fails(self):
        result = validate("Generally speaking, platforms like Orion are common.")
        assert result.valid is False
        assert "ungrounded_claim" in result.reason

    def test_ungrounded_claim_as_an_ai_fails(self):
        result = validate("As an AI, I can tell you that Orion is great.")
        assert result.valid is False
        assert "ungrounded_claim" in result.reason

    def test_validation_result_is_frozen(self):
        result = validate("clean text")
        with pytest.raises(FrozenInstanceError):
            result.valid = False  # type: ignore[misc]

    def test_orchestrator_replaces_bad_output(self, monkeypatch):
        """If the LLM returns comparison language, orchestrator substitutes fallback."""
        def bad_generate(_messages):
            return "When you compare Orion to legacy systems, it is better."

        monkeypatch.setattr(orchestrator_mod, "generate", bad_generate)

        orch = Orchestrator()
        r = orch.ask("tell me about ingestion")
        assert r.answer == FALLBACK_MESSAGE
        # The fallback (not the bad answer) should be in the window.
        assert orch.session.window.turns()[-1].assistant == FALLBACK_MESSAGE