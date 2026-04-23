"""
Build a FAISS index from data/chunks.json.

Pipeline:
    chunks.json  ->  embed all texts  ->  IndexFlatIP  ->  faiss.index + faiss_meta.json

The metadata sidecar uses positional binding: chunks[i] in the sidecar
corresponds to FAISS row i. The sidecar header records the embedding model,
dim, and metric so the retriever can detect mismatches at load time.

No CLI, no LLM. Pure build pipeline; called by scripts/build_index.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from config import settings
from retrieval.embedder import EMBEDDING_DIM, embed


def _load_chunks_json(path: Path) -> list[dict]:
    """Load and shape-check the chunk list produced by Phase 2."""
    if not path.exists():
        raise FileNotFoundError(
            f"Chunk file not found at {path}. "
            "Run `python -m scripts.build_chunks` first."
        )
    with path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"{path} must contain a non-empty JSON array.")
    for i, c in enumerate(chunks):
        if not isinstance(c, dict) or "text" not in c or "metadata" not in c:
            raise ValueError(
                f"{path}: item at index {i} is not a valid chunk "
                "(expected keys: 'text', 'metadata')."
            )
    return chunks


def _write_meta(meta_path: Path, chunks: list[dict]) -> None:
    """Write the metadata sidecar with integrity-stamp header."""
    payload = {
        "model":  settings.EMBEDDING_MODEL_NAME,
        "dim":    EMBEDDING_DIM,
        "metric": settings.FAISS_METRIC,
        "count":  len(chunks),
        "chunks": chunks,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def build_index(
    chunks: list[dict] | None = None,
    *,
    index_path: Path | None = None,
    meta_path: Path | None = None,
) -> tuple[Path, Path]:
    """
    Build a FAISS IndexFlatIP and persist it alongside its metadata sidecar.

    Parameters
    ----------
    chunks : list[dict] | None
        If None, loads from settings.DATA_DIR / "chunks.json".
        Pass a list to inject fixtures in tests.
    index_path : Path | None
        Override for the FAISS index file. Defaults to settings.FAISS_INDEX_PATH.
    meta_path : Path | None
        Override for the metadata sidecar. Defaults to settings.FAISS_META_PATH.

    Returns
    -------
    (Path, Path)
        The (index_path, meta_path) actually written.

    Raises
    ------
    FileNotFoundError
        If chunks=None and chunks.json is missing.
    ValueError
        If chunk file or list is malformed, or the assumed metric is unsupported.
    RuntimeError
        If the embedder produces a row count that disagrees with the input.
    """
    if chunks is None:
        chunks = _load_chunks_json(settings.DATA_DIR / "chunks.json")

    index_path = index_path or settings.FAISS_INDEX_PATH
    meta_path  = meta_path  or settings.FAISS_META_PATH

    if settings.FAISS_METRIC != "ip":
        raise ValueError(
            f"This builder assumes FAISS_METRIC='ip' (cosine via normalized "
            f"inner product). Got {settings.FAISS_METRIC!r}."
        )

    texts = [c["text"] for c in chunks]
    vectors = embed(texts)  # (N, EMBEDDING_DIM), float32, L2-normalized

    if vectors.shape[0] != len(chunks):
        raise RuntimeError(
            f"Embedder returned {vectors.shape[0]} vectors for {len(chunks)} chunks."
        )

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(vectors)
    assert index.ntotal == len(chunks), "Post-condition: index row count must match chunks"

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    _write_meta(meta_path, chunks)

    return index_path, meta_path