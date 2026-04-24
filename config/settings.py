"""
Central configuration for Orion GPT.

Import-only: no filesystem reads, no model loads, no network calls.
All tunable constants live here. Change a value once, it propagates everywhere.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# settings.py lives at <root>/config/settings.py, so parents[1] is the project root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
ORION_DATA_PATH: Path = DATA_DIR / "orion_data.json"      # user-supplied dataset
FAISS_INDEX_PATH: Path = DATA_DIR / "faiss.index"         # built in Phase 3
FAISS_META_PATH: Path = DATA_DIR / "faiss_meta.json"      # chunk metadata sidecar

# ---------------------------------------------------------------------------
# Embedding model (gte-base-en-v1.5, 768-dim, CPU)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME: str = "Alibaba-NLP/gte-base-en-v1.5"
EMBEDDING_DIM: int = 768
EMBEDDING_DEVICE: str = "cpu"
EMBEDDING_NORMALIZE: bool = True              # L2-normalize so IP == cosine
EMBEDDING_TRUST_REMOTE_CODE: bool = True      # gte-base ships custom modeling code

# ---------------------------------------------------------------------------
# FAISS vector store
# ---------------------------------------------------------------------------
FAISS_TOP_K: int = 5
FAISS_METRIC: str = "ip"                      # inner product on normalized vecs = cosine

# Hybrid retrieval: exact name/alias matches get a lexical boost added to the
# dense cosine score. Raises recall on entity-name queries ("What is Orion?")
# that pure semantic similarity misses on an entity-heavy corpus.
RETRIEVAL_LEXICAL_BOOST: float = 0.8          # added to cos-sim when name/alias matches query
RETRIEVAL_LEXICAL_MIN_SCORE: float = 0.5      # min lexical score (0..1) to pull a chunk in
RETRIEVAL_DENSE_POOL_MULTIPLIER: int = 6      # FAISS pool size = top_k * this, min 30

# ---------------------------------------------------------------------------
# LLM (Ollama, OpenAI-compatible API)
# ---------------------------------------------------------------------------
LLM_BASE_URL: str = "http://localhost:11434/v1"
LLM_API_KEY: str = "ollama"                   # Ollama ignores the value but openai client requires one
LLM_MODEL: str = "llama3.1:8b"
LLM_TEMPERATURE: float = 0.2
LLM_MAX_TOKENS: int = 768
LLM_TIMEOUT_S: int = 120

# ---------------------------------------------------------------------------
# Memory / conversation context
# ---------------------------------------------------------------------------
TOPIC_MEMORY_MAX_TURNS: int = 3               # turns before topic memory is considered stale
CONVERSATION_WINDOW_SIZE: int = 4             # last N (user, assistant) pairs passed to prompt
TOPIC_STALE_WARN_AFTER: int = 3

# ---------------------------------------------------------------------------
# Intent / routing messages
# ---------------------------------------------------------------------------
BLOCKED_INTENT_MESSAGE: str = (
    "Comparison queries are not supported in this version. "
    "I can explain individual Orion topics in depth. "
    "Would you like me to explain {topic} instead?"
)