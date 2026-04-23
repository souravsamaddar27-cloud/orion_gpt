"""
Query enrichment for progressive deepening (Pattern 3).

When the user's follow-up is ambiguous ("How does it scale?") and a topic
exists in memory, prepend the topic so the retriever has a concrete subject
to embed. If the query already mentions a domain keyword, leave it alone
to avoid doubling noise.

Deterministic. No LLM, no embedding, no retrieval.
"""

from __future__ import annotations

from core.topic_memory import extract_topic


def enrich(query: str, topic: str | None) -> str:
    """
    Return the query, optionally prepended with the current topic.

    Rules:
        1. No topic in memory     -> return query unchanged.
        2. Query self-identifies  -> return query unchanged.
           (extract_topic(query) is not None)
        3. Otherwise              -> return f"{topic}: {query}".

    The function is total: any non-empty string input returns a non-empty
    string output.
    """
    q = (query or "").strip()
    if not q:
        return q

    if not topic:
        return q

    if extract_topic(q) is not None:
        return q

    return f"{topic}: {q}"