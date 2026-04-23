"""
Assemble OpenAI-format chat messages from retrieved chunks + conversation window.

The system message establishes:
  - grounding constraint (answer ONLY from CONTEXT)
  - citation requirement ([Source: entity_id] after factual claims)
  - gap acknowledgement (explicitly flag what isn't covered)
  - packed CONTEXT block with citation-ready chunk rendering

The user message carries:
  - optional "Recent conversation:" excerpt from ConversationWindow
  - the enriched query (already topic-prepended upstream if needed)

No LLM call, no retrieval, no embedding. Pure text assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from core.topic_memory import ConversationWindow
from retrieval.retriever import RetrievedChunk


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# Conservative character budget for the whole prompt. 1 token ~= 4 chars for
# English prose; llama3.1:8b accepts 8k-128k tokens depending on config, so
# 12000 chars (~3000 tokens) leaves generous headroom for the completion.
_MAX_PROMPT_CHARS: int = 12_000

# Floor per chunk. Chunks below this after truncation are dropped entirely
# rather than kept as useless stubs.
_MIN_CHUNK_CHARS: int = 200


SYSTEM_INSTRUCTIONS: str = (
    "You are Orion GPT, an assistant that answers questions about the Orion "
    "platform and its products.\n"
    "\n"
    "HARD RULES:\n"
    "  1. Answer ONLY using facts present in the CONTEXT block below. "
    "Do not use outside knowledge.\n"
    "  2. After each factual claim, cite the supporting source inline as "
    "[Source: <entity_id>]. Use the entity_id exactly as shown in the context.\n"
    "  3. If the CONTEXT does not contain sufficient information to fully "
    "answer, state clearly what is known and explicitly flag what is not "
    "covered. Do not guess or fill gaps.\n"
    "  4. Prefer the exact wording of non-responsibilities and boundaries "
    "(\"NOT responsible for ...\", \"does NOT own ...\") when the question "
    "touches on what a component/capability does not do.\n"
    "  5. Keep answers concise and structured. Use short paragraphs or "
    "bulleted lists when helpful.\n"
)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Prompt:
    messages: list[dict]
    stats: dict


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _render_chunk(chunk: RetrievedChunk) -> str:
    entity_id = chunk.metadata.get("entity_id", "unknown")
    return f"[Source: {entity_id}]\n{chunk.text}"


def _render_history(window: ConversationWindow | None) -> str:
    if window is None or len(window) == 0:
        return ""
    lines: list[str] = ["Recent conversation:"]
    for turn in window.turns():
        lines.append(f"Q: {turn.user}")
        lines.append(f"A: {turn.assistant}")
    lines.append("")  # trailing blank line
    return "\n".join(lines)


def _pack_chunks(
    chunks: Iterable[RetrievedChunk],
    budget_chars: int,
) -> tuple[list[str], int]:
    """
    Pack rendered chunks into the budget, top-ranked first. Returns the list
    of kept rendered blocks and a count of dropped chunks.
    """
    kept: list[str] = []
    used = 0
    dropped = 0
    for chunk in chunks:
        block = _render_chunk(chunk)
        needed = len(block) + len("\n---\n")
        if used + needed <= budget_chars:
            kept.append(block)
            used += needed
            continue
        # Try truncating this chunk to fit. Only keep the truncated form if
        # it still carries meaningful content.
        remaining = budget_chars - used - len("\n---\n[Source: ]\n") - len(
            chunk.metadata.get("entity_id", "")
        )
        if remaining >= _MIN_CHUNK_CHARS:
            truncated_text = chunk.text[:remaining].rstrip() + " ..."
            kept.append(
                f"[Source: {chunk.metadata.get('entity_id', 'unknown')}]\n"
                f"{truncated_text}"
            )
            used = budget_chars  # budget is effectively spent
        else:
            dropped += 1
    return kept, dropped


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_prompt(
    query: str,
    chunks: list[RetrievedChunk],
    window: ConversationWindow | None = None,
) -> Prompt:
    """
    Build the final OpenAI-format messages list for the LLM call.

    Parameters
    ----------
    query : str
        The enriched user query (topic-prepended by the orchestrator if needed).
    chunks : list[RetrievedChunk]
        Retrieved chunks, already ranked (highest score first).
    window : ConversationWindow | None
        Optional recent-turn history for pronoun/continuity resolution only.
        Does NOT influence chunk ranking.

    Returns
    -------
    Prompt
        Frozen dataclass holding the messages and a small stats dict.
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")

    history_text = _render_history(window)

    # Reserve space for instructions + history + question, rest is chunks.
    fixed_cost = (
        len(SYSTEM_INSTRUCTIONS)
        + len(history_text)
        + len(query)
        + len("\n\nCONTEXT:\n")
        + len("\n\nQuestion: ")
        + 200  # safety margin for role tags, separators
    )
    chunk_budget = max(_MAX_PROMPT_CHARS - fixed_cost, _MIN_CHUNK_CHARS)

    kept_blocks, dropped = _pack_chunks(chunks, chunk_budget)
    context_block = "\n---\n".join(kept_blocks) if kept_blocks else "(no context retrieved)"

    system_content = f"{SYSTEM_INSTRUCTIONS}\nCONTEXT:\n{context_block}"

    user_parts: list[str] = []
    if history_text:
        user_parts.append(history_text)
    user_parts.append(f"Question: {query}")
    user_content = "\n".join(user_parts)

    messages = [
        {"role": "system", "content": system_content},
        {"role": "user",   "content": user_content},
    ]

    stats = {
        "chunks_retrieved": len(chunks),
        "chunks_kept": len(kept_blocks),
        "chunks_dropped": dropped,
        "approx_chars": len(system_content) + len(user_content),
        "has_history": bool(history_text),
    }
    return Prompt(messages=messages, stats=stats)