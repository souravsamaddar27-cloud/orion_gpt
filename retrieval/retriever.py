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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import faiss

from config import settings
from retrieval.embedder import EMBEDDING_DIM, embed


class RetrieverError(Exception):
    """Raised when the persisted index/metadata is missing, malformed, or stale."""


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
    Retrieve the top-k most semantically similar chunks for `query`.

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
        Sorted by descending score. May be shorter than top_k if negative-score
        results were filtered out, or if the corpus has fewer total chunks.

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

    # Cap k at corpus size so FAISS doesn't pad with -1 row ids.
    k_effective = min(k, index.ntotal)

    qvec = embed(query)  # (1, EMBEDDING_DIM), float32, normalized
    scores, ids = index.search(qvec, k_effective)

    results: list[RetrievedChunk] = []
    for rank, (row_id, score) in enumerate(zip(ids[0].tolist(), scores[0].tolist())):
        if row_id < 0:        # FAISS sentinel for "no result"
            continue
        if score < 0.0:       # semantically opposite; worse than no chunk in prompt
            continue
        chunk = chunks[row_id]
        results.append(
            RetrievedChunk(
                score=float(score),
                rank=rank,
                row_id=int(row_id),
                text=chunk["text"],
                metadata=chunk["metadata"],
            )
        )
    return results