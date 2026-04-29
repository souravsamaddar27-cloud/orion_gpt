"""
Single-source embedding wrapper for Alibaba-NLP/gte-base-en-v1.5.

The model is loaded lazily on first use and cached at module level. Both the
index builder and the retriever import `embed` here, guaranteeing they use the
exact same encoder configuration (model, device, normalization, dtype).

No FAISS, no LLM. Just text -> vectors.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings

# Re-exported so callers can `from retrieval.embedder import EMBEDDING_DIM`
# without reaching into config.
EMBEDDING_DIM: int = settings.EMBEDDING_DIM

# Module-level singleton. Populated on first call to _load_model(). Never
# reassigned afterwards. Kept private so tests/users go through get_model().
_MODEL: Optional[SentenceTransformer] = None


def _load_model() -> SentenceTransformer:
    """Load gte-base-en-v1.5 (cached on disk after first call)."""
    import torch

    model = SentenceTransformer(
        settings.EMBEDDING_MODEL_NAME,
        device=settings.EMBEDDING_DEVICE,
        trust_remote_code=settings.EMBEDDING_TRUST_REMOTE_CODE,
    )

    # Workaround: transformers 5.x replaces non-persistent buffers with
    # uninitialized memory during state-dict loading, corrupting the
    # position_ids buffer that gte-base-en-v1.5's custom code relies on.
    # Re-fill it with the correct sequential values.
    # The HF model lives under .model (new sentence-transformers) or
    # .auto_model (gte-base-en-v1.5 custom remote code).
    transformer = model[0]
    hf_model = getattr(transformer, "model", None) or getattr(transformer, "auto_model", None)
    if hf_model is not None and hasattr(hf_model, "embeddings"):
        emb = hf_model.embeddings
        if hasattr(emb, "position_ids"):
            emb.position_ids = torch.arange(emb.position_ids.shape[0])

    return model


def get_model() -> SentenceTransformer:
    """Return the singleton model, loading it on first call."""
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model()
    return _MODEL


def embed(texts: str | list[str]) -> np.ndarray:
    """
    Encode one or more strings into a (N, EMBEDDING_DIM) float32 array.

    Always returns a 2D array, even for single-string input. Vectors are
    L2-normalized when settings.EMBEDDING_NORMALIZE is True, so inner product
    equals cosine similarity downstream.

    Parameters
    ----------
    texts : str | list[str]
        A single string or a list of strings to encode.

    Returns
    -------
    np.ndarray
        Shape (N, EMBEDDING_DIM), dtype float32, C-contiguous.
        Suitable for direct passing to FAISS .add() / .search().
    """
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    model = get_model()
    vectors = model.encode(
        texts,
        normalize_embeddings=settings.EMBEDDING_NORMALIZE,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    # Force the contract FAISS depends on: float32, 2D, contiguous.
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedder produced unexpected shape {vectors.shape}; "
            f"expected (*, {EMBEDDING_DIM})."
        )
    return vectors