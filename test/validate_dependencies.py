"""
Phase 1 - Step 1.6: Full Dependency Validation
==============================================
Verifies every runtime dependency is importable AND functional.

Run:
    python test/validate_dependencies.py
"""

from __future__ import annotations

import platform
import sys
import time
import traceback
from typing import Callable


# ----------------------------- helpers ------------------------------------

class Status:
    OK = "[ OK ]"
    FAIL = "[FAIL]"
    WARN = "[WARN]"


results: list[tuple[str, str, str]] = []  # (name, status, detail)


def check(name: str, fn: Callable[[], str]) -> None:
    start = time.perf_counter()
    try:
        detail = fn() or ""
        elapsed = time.perf_counter() - start
        print(f"{Status.OK} {name:<30} {detail}  ({elapsed:.2f}s)")
        results.append((name, Status.OK, detail))
    except Exception as e:  # noqa: BLE001
        elapsed = time.perf_counter() - start
        print(f"{Status.FAIL} {name:<30} {type(e).__name__}: {e}  ({elapsed:.2f}s)")
        traceback.print_exc(limit=1)
        results.append((name, Status.FAIL, f"{type(e).__name__}: {e}"))


# ----------------------------- checks -------------------------------------

def check_python() -> str:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        raise RuntimeError(f"Python >= 3.10 required, found {major}.{minor}")
    return f"Python {platform.python_version()} on {platform.system()}"


def check_numpy() -> str:
    import numpy as np
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.linalg.norm(a)
    assert abs(b - (14.0 ** 0.5)) < 1e-5
    return f"numpy {np.__version__}"


def check_faiss() -> str:
    import faiss
    import numpy as np

    dim = 16
    index = faiss.IndexFlatL2(dim)
    rng = np.random.default_rng(0)
    vectors = rng.random((10, dim), dtype=np.float32)
    index.add(vectors)
    distances, ids = index.search(vectors[:1], k=3)
    assert ids.shape == (1, 3)
    assert ids[0, 0] == 0  # nearest to itself
    return f"faiss {faiss.__version__}, ntotal={index.ntotal}"


def check_sentence_transformers() -> str:
    # Only verify import + class is callable shape; avoid heavy model download here.
    import sentence_transformers
    from sentence_transformers import SentenceTransformer  # noqa: F401
    return f"sentence-transformers {sentence_transformers.__version__}"


def check_embedding_model() -> str:
    """Loads the small MiniLM model; downloads on first run (~90MB)."""
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    emb = model.encode(["hello world", "medical device platform"],
                       normalize_embeddings=True)
    emb = np.asarray(emb, dtype=np.float32)
    assert emb.shape == (2, 384), f"unexpected shape {emb.shape}"
    return f"dim={emb.shape[1]}"


def check_openai_client() -> str:
    from openai import OpenAI  # noqa: F401
    import openai
    return f"openai {openai.__version__}"


def check_ollama_reachable() -> str:
    """Hits the local Ollama OpenAI-compatible endpoint."""
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    models = client.models.list()
    names = [m.id for m in models.data]
    if not names:
        raise RuntimeError("Ollama returned no models. Pull one: `ollama pull llama3.1:8b`")
    return f"models={names}"


def check_ollama_generation() -> str:
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    # Pick first available chat model
    models = [m.id for m in client.models.list().data]
    model = "llama3.1:8b" if "llama3.1:8b" in models else models[0]
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
        temperature=0.0,
        max_tokens=5,
    )
    content = (resp.choices[0].message.content or "").strip()
    return f"{model} -> {content!r}"


def check_pytest() -> str:
    import pytest
    return f"pytest {pytest.__version__}"


# ----------------------------- main ---------------------------------------

def main() -> int:
    print("=" * 70)
    print("Orion GPT - Phase 1.6 Full Dependency Validation")
    print("=" * 70)

    check("Python runtime", check_python)
    check("numpy", check_numpy)
    check("faiss-cpu", check_faiss)
    check("sentence-transformers", check_sentence_transformers)
    check("embedding model load", check_embedding_model)
    check("openai client import", check_openai_client)
    check("Ollama server reachable", check_ollama_reachable)
    check("Ollama chat completion", check_ollama_generation)
    check("pytest", check_pytest)

    print("=" * 70)
    passed = sum(1 for _, s, _ in results if s == Status.OK)
    failed = sum(1 for _, s, _ in results if s == Status.FAIL)
    print(f"Summary: {passed} passed, {failed} failed, {len(results)} total")
    print("=" * 70)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
