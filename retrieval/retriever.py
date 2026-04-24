"""
Query-time retrieval over the persisted FAISS index.

Pure function of the query string: same input -> same chunks out.
No memory, no enrichment, no LLM. Phase 4 layers all of those on top.

The index and metadata are loaded lazily on first `retrieve()` call and
cached at module level. Header stamps in faiss_meta.json are verified
against current settings to detect model-mismatch silently-wrong results.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import faiss

from config import settings
from retrieval.embedder import EMBEDDING_DIM, embed


class RetrieverError(Exception):
    """Raised when the persisted index/metadata is missing, malformed, or stale."""


# ---------------------------------------------------------------------------
# Lexical matching (for hybrid retrieval)
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "of", "for", "and", "or", "to", "in", "on", "with", "by", "from",
    "what", "how", "does", "do", "did", "tell", "me", "about",
    "can", "you", "i", "this", "that", "these", "those", "it",
    "as", "at", "if", "when", "where", "why", "which", "who",
})

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    """Lowercase alphanumeric tokens, minus stopwords, min length 3."""
    return {t for t in _WORD_RE.findall(s.lower()) if len(t) > 2 and t not in _STOPWORDS}


def _lexical_score(query_lower: str, query_tokens: set[str], metadata: dict) -> float:
    """
    Score how strongly an entity's name/aliases match the query. Range [0, 1].

    1.0 = exact phrase match of name or alias in the query.
    0..1 = fraction of name/alias tokens found in the query.

    Stopwords and short tokens are ignored on both sides so generic words like
    "the" or "is" don't inflate the score.
    """
    names: list[str] = [metadata.get("name") or ""]
    names.extend(metadata.get("aliases") or [])
    names = [n for n in names if n]
    if not names:
        return 0.0

    best = 0.0
    for n in names:
        n_lower = n.lower().strip()
        if not n_lower:
            continue
        # Exact phrase hit: the full entity name appears verbatim in the query.
        if n_lower in query_lower:
            return 1.0
        # Otherwise: token-overlap ratio against this name.
        name_tokens = _tokens(n_lower)
        if not name_tokens:
            continue
        overlap = len(name_tokens & query_tokens) / len(name_tokens)
        if overlap > best:
            best = overlap
    return best


@dataclass(frozen=True)
class RetrievedChunk:
    """One result from a similarity search."""
    score: float       # cosine similarity in [-1, 1]; higher is better
    rank: int          # 0-indexed position in the returned list
    row_id: int        # FAISS row id, useful for debugging / dedup
    text: str          # the chunk text suitable for prompt injection
    metadata: dict     # entity_id, entity_type, name, owner, etc.


# Module-level cache. Both populated together by _ensure_loaded().
_INDEX: Optional[faiss.Index] = None
_META:  Optional[dict] = None


def _load_index_and_meta(
    index_path: Path,
    meta_path: Path,
) -> tuple[faiss.Index, dict]:
    """Read both files from disk and verify integrity stamps."""
    if not index_path.exists():
        raise RetrieverError(
            f"FAISS index not found at {index_path}. "
            "Run `python -m scripts.build_index` first."
        )
    if not meta_path.exists():
        raise RetrieverError(
            f"FAISS metadata not found at {meta_path}. "
            "Run `python -m scripts.build_index` first."
        )

    index = faiss.read_index(str(index_path))
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    # Integrity: header stamps must match current settings, else any retrieval
    # would silently mix incompatible embeddings.
    if meta.get("model") != settings.EMBEDDING_MODEL_NAME:
        raise RetrieverError(
            f"Index built with model={meta.get('model')!r} but settings says "
            f"{settings.EMBEDDING_MODEL_NAME!r}. Rebuild the index."
        )
    if meta.get("dim") != EMBEDDING_DIM or index.d != EMBEDDING_DIM:
        raise RetrieverError(
            f"Dim mismatch (index.d={index.d}, meta.dim={meta.get('dim')}, "
            f"settings.EMBEDDING_DIM={EMBEDDING_DIM}). Rebuild the index."
        )
    if meta.get("metric") != settings.FAISS_METRIC:
        raise RetrieverError(
            f"Metric mismatch (meta.metric={meta.get('metric')!r}, "
            f"settings.FAISS_METRIC={settings.FAISS_METRIC!r}). Rebuild the index."
        )

    chunks = meta.get("chunks") or []
    if len(chunks) != index.ntotal:
        raise RetrieverError(
            f"Row-count mismatch: index has {index.ntotal} vectors but "
            f"metadata has {len(chunks)} chunks. Rebuild the index."
        )

    return index, meta


def _ensure_loaded() -> tuple[faiss.Index, dict]:
    """Lazily populate the module-level cache and return both objects."""
    global _INDEX, _META
    if _INDEX is None or _META is None:
        _INDEX, _META = _load_index_and_meta(
            settings.FAISS_INDEX_PATH,
            settings.FAISS_META_PATH,
        )
    return _INDEX, _META


def warm_up() -> None:
    """Preload the embedder model + index. Call once at app startup if desired."""
    _ensure_loaded()
    # Touch the embedder so the first real query doesn't pay model-load cost.
    embed("warm-up")


def retrieve(query: str, top_k: int | None = None) -> list[RetrievedChunk]:
    """
    Retrieve the top-k chunks for `query` using hybrid dense + lexical scoring.

    Scoring:
        final = cos_sim(query, chunk)  +  LEXICAL_BOOST * lexical_match(query, name/aliases)

    The lexical term fixes the common failure mode on entity-heavy corpora
    where "What is Orion?" is semantically diffuse and gets beaten by
    generic capability/constraint chunks that share vocabulary. An exact
    name hit (lex=1.0) adds settings.RETRIEVAL_LEXICAL_BOOST to the score.

    Candidate pool:
        * top-N from FAISS (N = top_k * RETRIEVAL_DENSE_POOL_MULTIPLIER, min 30)
        * any chunk whose name/alias lexical score >= RETRIEVAL_LEXICAL_MIN_SCORE

    Pure function: identical query -> identical results, no hidden state.

    Parameters
    ----------
    query : str
        The user query (already enriched / normalized by the caller, if needed).
    top_k : int | None
        Number of results to return. Defaults to settings.FAISS_TOP_K.

    Returns
    -------
    list[RetrievedChunk]
        Sorted by descending fused score.

    Raises
    ------
    RetrieverError
        Index/metadata missing, malformed, or stale relative to settings.
    ValueError
        Empty query string.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    k = top_k if top_k is not None else settings.FAISS_TOP_K
    if k <= 0:
        raise ValueError(f"top_k must be > 0, got {k}")

    index, meta = _ensure_loaded()
    chunks = meta["chunks"]

    # --- Dense pool -------------------------------------------------------
    pool_k = min(max(k * settings.RETRIEVAL_DENSE_POOL_MULTIPLIER, 30), index.ntotal)
    qvec = embed(query)  # (1, EMBEDDING_DIM), float32, normalized
    dense_scores_arr, ids = index.search(qvec, pool_k)

    dense_scores: dict[int, float] = {}
    for row_id, score in zip(ids[0].tolist(), dense_scores_arr[0].tolist()):
        if row_id >= 0:
            dense_scores[int(row_id)] = float(score)

    # --- Lexical pass (bounded; corpus is small, sub-millisecond) --------
    query_lower = query.lower()
    query_tokens = _tokens(query_lower)
    lex_scores: dict[int, float] = {}
    for row_id, chunk in enumerate(chunks):
        lex = _lexical_score(query_lower, query_tokens, chunk["metadata"])
        if lex >= settings.RETRIEVAL_LEXICAL_MIN_SCORE:
            lex_scores[row_id] = lex

    # --- Fuse ------------------------------------------------------------
    candidates = set(dense_scores) | set(lex_scores)
    boost = settings.RETRIEVAL_LEXICAL_BOOST

    fused: list[tuple[int, float]] = []
    for rid in candidates:
        dense = dense_scores.get(rid, 0.0)
        lex = lex_scores.get(rid, 0.0)
        final = dense + boost * lex
        if final <= 0.0:
            continue
        fused.append((rid, final))

    fused.sort(key=lambda x: x[1], reverse=True)

    results: list[RetrievedChunk] = []
    for rank, (row_id, final) in enumerate(fused[:k]):
        chunk = chunks[row_id]
        results.append(
            RetrievedChunk(
                score=float(final),
                rank=rank,
                row_id=int(row_id),
                text=chunk["text"],
                metadata=chunk["metadata"],
            )
        )
    return results