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
CONVERSATION_WINDOW_SIZE: int = 6             # last N (user, assistant) pairs passed to prompt
CONVERSATION_WINDOW_SUMMARY_AFTER: int = 4    # turns older than last N are summarised compactly
MAX_HISTORY_CHARS: int = 2_000                # hard cap for rendered history inside prompt
TOPIC_STALE_WARN_AFTER: int = 3
TOPIC_HISTORY_SIZE: int = 3                   # max topics kept in topic stack (newest first)

# ---------------------------------------------------------------------------
# Intent / routing messages
# ---------------------------------------------------------------------------
BLOCKED_INTENT_MESSAGE: str = (
    "Comparison queries are not supported in this version. "
    "I can explain individual Orion topics in depth. "
    "Would you like me to explain {topic} instead?"
)