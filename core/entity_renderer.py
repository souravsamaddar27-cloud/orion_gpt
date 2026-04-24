"""
Render structured Orion entities into narrative text suitable for embedding.

Each entity_type has its own template that surfaces type-specific fields as
prose. Opening line always includes the name and a human-readable type label,
so name- and type-based queries still match even on short entities.

No I/O, no embedding, no LLM.
"""

from __future__ import annotations

from typing import Callable

from config.keywords import ENTITY_TYPE_MAP


class RenderError(Exception):
    """Raised when an entity cannot be rendered (e.g. unknown entity_type)."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _section(label: str, items: list[str] | None) -> str:
    """Render a labeled bulleted section as prose, or '' if items is empty/None."""
    if not items:
        return ""
    joined = "; ".join(str(x).strip().rstrip(".") for x in items if str(x).strip())
    if not joined:
        return ""
    return f"{label}: {joined}. "


def _sentence(label: str, value: str | None) -> str:
    """Render a single-value section, or '' if value is empty/None."""
    if not value or not str(value).strip():
        return ""
    text = str(value).strip().rstrip(".")
    return f"{label}: {text}. "


def _header(entity: dict) -> str:
    """Opening block: name-dominant prefix so the embedding is strongly anchored
    on the entity's identity, not its generic description.

    Pattern:
        "<Name>. <Name> is a <Type Label>[ owned by <owner>].
         Also known as: <aliases>. Topic: <Name>."

    The name is intentionally repeated 3-4 times. On a 622-entity corpus,
    name-based queries ("What is Orion?") must dominate over generic keyword
    overlap with descriptions of other entities.
    """
    name = entity["name"]
    type_label = ENTITY_TYPE_MAP.get(entity["entity_type"], entity["entity_type"].title())
    owner = entity.get("owner")
    aliases = entity.get("aliases") or []

    head = f"{name}. {name} is a {type_label}"
    if owner:
        head += f" owned by {owner}"
    head += ". "

    if aliases:
        alias_str = ", ".join(str(a).strip() for a in aliases if str(a).strip())
        if alias_str:
            head += f"Also known as: {alias_str}. "

    head += f"Topic: {name}. "
    return head


def render_relationships(entity: dict) -> str:
    """Render the relationships list as prose. Empty string if none."""
    rels = entity.get("relationships") or []
    if not rels:
        return ""
    parts: list[str] = []
    for r in rels:
        rtype = str(r.get("type", "related to")).replace("_", " ")
        target = r.get("target_id", "")
        context = r.get("context", "")
        if context:
            parts.append(f"{rtype} {target} ({context})")
        else:
            parts.append(f"{rtype} {target}")
    return "Related to: " + "; ".join(parts) + ". "


# ---------------------------------------------------------------------------
# Type-specific renderers
# ---------------------------------------------------------------------------

def _render_product(e: dict) -> str:
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Purpose", e.get("purpose"))
        + _sentence("What breaks without it", e.get("what_breaks_without"))
        + _sentence("Deployment model", e.get("deployment_model"))
        + _sentence("Product type", e.get("product_type"))
        + _sentence("Orion tier", e.get("orion_tier"))
        + _sentence("Status", e.get("status"))
        + _sentence("User visibility", e.get("user_visibility"))
        + _section("Primary users", e.get("primary_users"))
        + render_relationships(e)
    ).strip()


def _render_component(e: dict) -> str:
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Execution context", e.get("execution_context"))
        + _section("It is responsible for", e.get("responsibilities"))
        + _section("It is explicitly NOT responsible for", e.get("non_responsibilities"))
        + _section("Depends on", e.get("depends_on"))
        + _sentence("It exists because", e.get("why_exists"))
        + render_relationships(e)
    ).strip()


def _render_capability(e: dict) -> str:
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Responsibility class", e.get("responsibility_class"))
        + _section("It owns", e.get("what_it_owns"))
        + _section("It explicitly does NOT own", e.get("what_it_does_not_own"))
        + _section("Consumed by", e.get("consumed_by"))
        + _sentence("Enforcement model", e.get("enforcement_model"))
        + render_relationships(e)
    ).strip()


def _render_workflow(e: dict) -> str:
    steps = e.get("steps") or []
    steps_text = ""
    if steps:
        numbered = "; ".join(f"({i + 1}) {s}" for i, s in enumerate(steps))
        steps_text = f"Steps: {numbered}. "
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Trigger", e.get("trigger"))
        + steps_text
        + _sentence("Completion condition", e.get("completion_condition"))
        + _section("Safety gates", e.get("safety_gates"))
        + _section("Failure handling", e.get("failure_handling"))
        + _section("Invariants", e.get("invariants"))
        + render_relationships(e)
    ).strip()


def _render_decision(e: dict) -> str:
    alts = e.get("alternatives_rejected") or []
    alts_text = ""
    if alts:
        rendered_alts = "; ".join(
            f"{a.get('option', '?')} (rejected because: {a.get('rejection_reason', '?')})"
            for a in alts
        )
        alts_text = f"Alternatives rejected: {rendered_alts}. "
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Decision statement", e.get("decision_statement"))
        + _section("Rationale", e.get("rationale"))
        + _section("Tradeoffs accepted", e.get("tradeoffs_accepted"))
        + alts_text
        + render_relationships(e)
    ).strip()


def _render_constraint(e: dict) -> str:
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Constraint type", e.get("constraint_type"))
        + _section("What this prevents", e.get("what_is_prevented"))
        + _sentence("Why it exists", e.get("why_it_exists"))
        + _sentence("Contrast with", e.get("contrast_with"))
        + render_relationships(e)
    ).strip()


def _render_data_concept(e: dict) -> str:
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Concept type", e.get("concept_type"))
        + _sentence("Represents", e.get("represents"))
        + _section("Key attributes", e.get("key_attributes"))
        + _section("Data constraints", e.get("data_constraints"))
        + _section("Lifecycle states", e.get("lifecycle_states"))
        + render_relationships(e)
    ).strip()


def _render_problem(e: dict) -> str:
    return (
        _header(e)
        + f"{e['description']} "
        + _sentence("Problem domain", e.get("problem_domain"))
        + _section("Why it is hard", e.get("why_hard"))
        + _section("Consequences without a solution", e.get("consequences_without"))
        + _section("How it is solved", e.get("how_solved"))
        + render_relationships(e)
    ).strip()


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_RENDERERS: dict[str, Callable[[dict], str]] = {
    "product":      _render_product,
    "component":    _render_component,
    "capability":   _render_capability,
    "workflow":     _render_workflow,
    "decision":     _render_decision,
    "constraint":   _render_constraint,
    "data_concept": _render_data_concept,
    "problem":      _render_problem,
}


def render_entity(entity: dict) -> str:
    """
    Render a single entity as a narrative paragraph.

    Parameters
    ----------
    entity : dict
        A validated entity record (from core.data_loader.load_entities).

    Returns
    -------
    str
        Narrative text ready for embedding. Never empty.

    Raises
    ------
    RenderError
        If entity_type is not in the supported registry.
    """
    etype = entity.get("entity_type")
    renderer = _RENDERERS.get(etype)
    if renderer is None:
        raise RenderError(
            f"No renderer for entity_type={etype!r} "
            f"(entity_id={entity.get('entity_id', '<unknown>')!r}). "
            f"Supported: {sorted(_RENDERERS.keys())}."
        )
    text = renderer(entity)
    # Normalize whitespace: collapse multiple spaces from empty optional sections.
    return " ".join(text.split())