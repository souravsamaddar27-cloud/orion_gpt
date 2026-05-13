"""
Query-time retrieval over the persisted FAISS index.

Pure function of the query string: same input -> same chunks out.
No memory, no enrichment, no LLM. Phase 4 layers all of those on top.

The index and metadata are loaded lazily on first `retrieve()` call and
cached at module level. Header stamps in faiss_meta.json are verified
against current settings to detect model-mismatch silently-wrong results.
"""

from __future__ import annotations

import difflib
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


# ---------------------------------------------------------------------------
# Entity name boosting
# ---------------------------------------------------------------------------

# Minimum name length to consider for substring matching. Short names like
# "Orion" or "Audit" would match too broadly.
_MIN_NAME_BOOST_LEN: int = 12


def _find_name_matches(query: str, chunks: list[dict]) -> list[int]:
    """Return row_ids of chunks whose entity name is a substring of the query.

    Only names with length >= _MIN_NAME_BOOST_LEN are considered to avoid
    false-positive matches on short common words.  Matches are sorted by
    name length descending (longest/most-specific match first).
    """
    q_lower = query.lower()
    matches: list[tuple[int, int]] = []  # (name_len, row_id)
    for row_id, chunk in enumerate(chunks):
        name = chunk.get("metadata", {}).get("name", "")
        if len(name) < _MIN_NAME_BOOST_LEN:
            continue
        if name.lower() in q_lower:
            matches.append((len(name), row_id))
    # Longest match first — most specific wins.
    matches.sort(reverse=True)
    return [row_id for _, row_id in matches]


# ---------------------------------------------------------------------------
# Fuzzy name matching (handles typos)
# ---------------------------------------------------------------------------

_FUZZY_THRESHOLD: float = 0.6   # minimum SequenceMatcher ratio to consider
_FUZZY_MAX_RESULTS: int = 3     # max fuzzy matches to inject
_FUZZY_SCORE_TRIGGER: float = 0.5  # activate when best vector score < this

# Question prefixes to strip before fuzzy comparison
_QUESTION_PREFIXES: tuple[str, ...] = (
    "what is ", "what are ", "tell me about ", "explain ",
    "describe ", "how does ", "what does ",
)


def _normalize_for_fuzzy(text: str) -> str:
    """Lowercase, replace underscores/colons with spaces, strip question prefixes."""
    t = text.lower().replace("_", " ").replace(":", " ").strip()
    # Strip topic prefix like "legacy: "
    if ": " in t:
        t = t.split(": ", 1)[1]
    for prefix in _QUESTION_PREFIXES:
        if t.startswith(prefix):
            t = t[len(prefix):]
            break
    return t.strip()


def _fuzzy_name_matches(query: str, chunks: list[dict]) -> list[int]:
    """Return row_ids whose entity name or ID fuzzy-matches the query.

    Activated only as a fallback when vector search scores are poor.
    Uses difflib.SequenceMatcher — no external dependencies.
    """
    q_normalized = _normalize_for_fuzzy(query)
    if not q_normalized:
        return []

    scored: list[tuple[float, int]] = []
    for row_id, chunk in enumerate(chunks):
        metadata = chunk.get("metadata", {})
        name = metadata.get("name", "")
        entity_id = metadata.get("entity_id", "")

        # Compare against the human-readable name
        best_ratio = 0.0
        if name:
            name_lower = name.lower()
            ratio = difflib.SequenceMatcher(None, q_normalized, name_lower).ratio()
            best_ratio = max(best_ratio, ratio)

        # Compare against the entity_id slug (last segment, underscores→spaces)
        if entity_id and ":" in entity_id:
            slug = entity_id.rsplit(":", 1)[-1].replace("_", " ")
            slug_ratio = difflib.SequenceMatcher(None, q_normalized, slug).ratio()
            best_ratio = max(best_ratio, slug_ratio)

        if best_ratio >= _FUZZY_THRESHOLD:
            scored.append((best_ratio, row_id))

    scored.sort(reverse=True)
    return [row_id for _, row_id in scored[:_FUZZY_MAX_RESULTS]]


def _passes_hard_gates(metadata: dict) -> bool:
    """Check whether a chunk's metadata passes the retrieval hard gates."""
    if settings.ALLOWED_ENTITY_TYPES:
        entity_type = metadata.get("entity_type", "")
        if entity_type not in settings.ALLOWED_ENTITY_TYPES:
            return False
    confidence = metadata.get("confidence")
    if confidence is not None and confidence < settings.MIN_CHUNK_CONFIDENCE:
        return False
    if settings.ALLOWED_PIPELINE_STATUSES:
        status = metadata.get("_pipeline_status", "canonical")
        if status not in settings.ALLOWED_PIPELINE_STATUSES:
            return False
    return True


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

    # --- Entity name boosting: inject exact name matches at the top ---
    boosted_row_ids: set[int] = set()
    results: list[RetrievedChunk] = []

    name_matches = _find_name_matches(query, chunks)
    for row_id in name_matches:
        chunk = chunks[row_id]
        metadata = chunk["metadata"]
        if not _passes_hard_gates(metadata):
            continue
        boosted_row_ids.add(row_id)
        results.append(
            RetrievedChunk(
                score=1.0,  # synthetic max score for boosted results
                rank=len(results),
                row_id=row_id,
                text=chunk["text"],
                metadata=metadata,
            )
        )

    # --- FAISS semantic search for remaining slots ---
    # Fetch a larger pool from FAISS for lexical re-ranking, capped at corpus size.
    pool_k = min(
        max(k * settings.RETRIEVAL_DENSE_POOL_MULTIPLIER, 30),
        index.ntotal,
    )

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

    for rank, (row_id, score) in enumerate(fused):
        if len(results) >= k:
            break
        if row_id < 0:        # FAISS sentinel for "no result"
            continue
        if score < 0.0:       # semantically opposite; worse than no chunk in prompt
            continue
        if row_id in boosted_row_ids:
            continue          # already boosted; no duplicates

        chunk = chunks[row_id]
        metadata = chunk["metadata"]

        if not _passes_hard_gates(metadata):
            continue

        results.append(
            RetrievedChunk(
                score=float(score),
                rank=len(results),
                row_id=int(row_id),
                text=chunk["text"],
                metadata=metadata,
            )
        )

    # --- Fuzzy fallback: activate when vector search scores are poor ---
    # Skip if exact name boosting already found results (no need for fuzzy).
    has_boosted = any(r.score == 1.0 for r in results)
    best_vector_score = max(
        (r.score for r in results if r.score != 1.0), default=0.0
    )
    if not has_boosted and best_vector_score < _FUZZY_SCORE_TRIGGER:
        fuzzy_matches = _fuzzy_name_matches(query, chunks)
        for row_id in fuzzy_matches:
            if row_id in boosted_row_ids:
                continue
            chunk = chunks[row_id]
            metadata = chunk["metadata"]
            if not _passes_hard_gates(metadata):
                continue
            boosted_row_ids.add(row_id)
            results.insert(0, RetrievedChunk(
                score=0.9,
                rank=0,
                row_id=row_id,
                text=chunk["text"],
                metadata=metadata,
            ))

        # Re-number ranks and trim to k
        results = results[:k]
        results = [
            RetrievedChunk(
                score=r.score, rank=i, row_id=r.row_id,
                text=r.text, metadata=r.metadata,
            )
            for i, r in enumerate(results)
        ]

    return results