"""
Keyword tables and domain mappings for deterministic intent routing
and topic extraction. No fuzzy matching, no ML — explicit and reviewable.

Consumers must lowercase the query once before matching against these tables.
"""

from __future__ import annotations

__all__ = [
    "RESET_KEYWORDS",
    "COMPARISON_KEYWORDS",
    "TOPIC_SWITCH_KEYWORDS",
    "ORION_DOMAINS",
    "ENTITY_TYPE_MAP",
]

# ---------------------------------------------------------------------------
# RESET_KEYWORDS — trigger RESET_CONTEXT intent (Pattern 4: topic switching)
# Clears topic memory + conversation window. Order-first check in classifier.
# ---------------------------------------------------------------------------
RESET_KEYWORDS: tuple[str, ...] = (
    "forget that",
    "forget everything",
    "start over",
    "start fresh",
    "reset",
    "new topic",
    "change topic",
    "switch topic",
    "never mind",
    "nevermind",
    "scratch that",
    "ignore previous",
    "ignore that",
    "clear context",
    "clear history",
)

# ---------------------------------------------------------------------------
# COMPARISON_KEYWORDS — trigger BLOCKED_INTENT
# MVP has a single Orion Knowledge Brain; cross-domain comparisons are
# unsupported and would hallucinate without grounding.
# ---------------------------------------------------------------------------
COMPARISON_KEYWORDS: tuple[str, ...] = (
    "compare",
    "comparison",
    " vs ",              # spaces guard against matching "vs" inside words
    " vs.",
    "versus",
    "difference between",
    "differences between",
    "similar to",
    "how does it differ",
    "how do they differ",
    "better than",
    "worse than",
    "pros and cons",
    "tradeoffs between",
    "trade-offs between",
)

# ---------------------------------------------------------------------------
# ORION_DOMAINS — known top-level Orion topics for deterministic topic
# extraction. Curated from plan/entity.json names + aliases. A later phase
# may union this with domains auto-discovered from data/orion_data.json.
# ---------------------------------------------------------------------------
ORION_DOMAINS: tuple[str, ...] = (
    # Products / platforms
    "orion",
    "orion platform",
    "smartsync",
    "astra",
    "smartsync astra",
    "carelink",
    "carelink network",
    # Platform capabilities
    "identity",
    "authentication",
    "authorization",
    "policy enforcement",
    "session",
    "session management",
    "audit",
    "security",
    "governance",
    "observability",
    "configuration",
    "trust boundary",
    "integration",
    # Architecture / decisions
    "architecture",
    "hybrid architecture",
    "edge",
    "cloud",
    "edge safety",
    # Components / workflows
    "device communication",
    "device programming",
    "device mediator",
    "device interaction",
    "remote monitoring",
    "ingestion",
    "analytics",
    "metrics",
    "kpis",
    "pipeline",
    "data model",
    "data lifecycle",
    "workflow",
    "failure handling",
    # Data concepts
    "clinical session",
    "actor",
    "data artifact",
    "audit record",
    "lifecycle state",
    # Problem / constraint domains
    "fragmentation",
    "compliance",
    "privacy",
    "safety",
    "clinical",
    "legacy",
)

# ---------------------------------------------------------------------------
# TOPIC_SWITCH_KEYWORDS — trigger "go back to previous topic" behaviour.
# Checked in the orchestrator (not the classifier) because the action depends
# on topic-stack state, not a dedicated Intent variant.
# ---------------------------------------------------------------------------
TOPIC_SWITCH_KEYWORDS: tuple[str, ...] = (
    "go back",
    "previous topic",
    "back to previous",
    "return to previous",
    "last topic",
)

# ---------------------------------------------------------------------------
# ENTITY_TYPE_MAP — maps entity_type enum (from plan/entity_template.json)
# to human-readable labels used in prompts and responses.
# All 8 schema enum values MUST be present.
# ---------------------------------------------------------------------------
ENTITY_TYPE_MAP: dict[str, str] = {
    "product":      "Product",
    "component":    "Component",
    "capability":   "Platform Capability",
    "workflow":     "Workflow",
    "decision":     "Architectural Decision",
    "constraint":   "Constraint / Boundary",
    "data_concept": "Data Concept",
    "problem":      "Problem",
}