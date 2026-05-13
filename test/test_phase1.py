"""
Phase 1 validation suite.

Offline checks only — no network, no model loads, no LLM calls.
Ollama reachability lives in test/validate_dependencies.py.

Run:
    pytest test/test_phase1.py -v
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest


# Project root is two levels up from this file: <root>/test/test_phase1.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Packages that must exist as importable directories
PACKAGE_DIRS = ("config", "core", "retrieval", "generation", "test")

# Top-level folders Phase 1 must have created
REQUIRED_DIRS = PACKAGE_DIRS + ("data",)

# Schema enum values from plan/entity_template.json — all 8 must be mapped
EXPECTED_ENTITY_TYPES = {
    "product", "component", "capability", "workflow",
    "decision", "constraint", "data_concept", "problem",
}

# Fields required on every entity per the schema
REQUIRED_ENTITY_KEYS = {
    "entity_id", "entity_type", "name", "description",
    "relationships", "source_document", "confidence",
}


# ---------------------------------------------------------------------------
# 1. Directory structure
# ---------------------------------------------------------------------------
def test_directories_exist():
    for name in REQUIRED_DIRS:
        path = PROJECT_ROOT / name
        assert path.is_dir(), f"Missing directory: {name}/"


# ---------------------------------------------------------------------------
# 2. Package markers
# ---------------------------------------------------------------------------
def test_init_files_exist():
    for pkg in PACKAGE_DIRS:
        init = PROJECT_ROOT / pkg / "__init__.py"
        assert init.is_file(), f"Missing package marker: {pkg}/__init__.py"


# ---------------------------------------------------------------------------
# 3. settings.py imports cleanly and constants have the right shape
# ---------------------------------------------------------------------------
def test_settings_imports_cleanly():
    settings = importlib.import_module("config.settings")

    # Paths
    assert isinstance(settings.PROJECT_ROOT, Path)
    assert settings.PROJECT_ROOT.is_dir()
    assert isinstance(settings.DATA_DIR, Path)
    assert isinstance(settings.ORION_DATA_PATH, Path)
    assert settings.ORION_DATA_PATH.parent == settings.DATA_DIR

    # Embedding
    assert settings.EMBEDDING_MODEL_NAME == "Alibaba-NLP/gte-base-en-v1.5"
    assert settings.EMBEDDING_DIM == 768
    assert settings.EMBEDDING_DEVICE in {"cpu", "cuda"}
    assert isinstance(settings.EMBEDDING_NORMALIZE, bool)

    # FAISS
    assert isinstance(settings.FAISS_TOP_K, int) and settings.FAISS_TOP_K > 0
    assert settings.FAISS_METRIC in {"ip", "l2"}

    # LLM (Ollama)
    assert settings.LLM_BASE_URL.startswith("http")
    assert settings.LLM_MODEL == "llama3.1:8b"
    assert 0.0 <= settings.LLM_TEMPERATURE <= 2.0
    assert settings.LLM_MAX_TOKENS > 0

    # Memory
    assert settings.TOPIC_MEMORY_MAX_TURNS > 0
    assert settings.CONVERSATION_WINDOW_SIZE > 0

    # Intent template must expose a {topic} placeholder
    assert "{topic}" in settings.BLOCKED_INTENT_MESSAGE


# ---------------------------------------------------------------------------
# 4. keywords.py imports cleanly; every table is populated
# ---------------------------------------------------------------------------
def test_keywords_imports_cleanly():
    kw = importlib.import_module("config.keywords")

    assert len(kw.RESET_KEYWORDS) > 0
    assert len(kw.COMPARISON_KEYWORDS) > 0
    assert len(kw.ORION_DOMAINS) > 0

    # Every keyword must be a non-empty lowercase string
    for table_name in ("RESET_KEYWORDS", "COMPARISON_KEYWORDS", "ORION_DOMAINS"):
        for item in getattr(kw, table_name):
            assert isinstance(item, str) and item.strip(), f"Empty entry in {table_name}"
            assert item == item.lower(), f"Non-lowercase entry in {table_name}: {item!r}"

    # ENTITY_TYPE_MAP must cover exactly the 8 schema enums
    assert set(kw.ENTITY_TYPE_MAP.keys()) == EXPECTED_ENTITY_TYPES, (
        f"ENTITY_TYPE_MAP keys mismatch. "
        f"Missing: {EXPECTED_ENTITY_TYPES - set(kw.ENTITY_TYPE_MAP.keys())}. "
        f"Extra:   {set(kw.ENTITY_TYPE_MAP.keys()) - EXPECTED_ENTITY_TYPES}."
    )
    for label in kw.ENTITY_TYPE_MAP.values():
        assert isinstance(label, str) and label.strip()


# ---------------------------------------------------------------------------
# 5. Dataset path is correctly configured; validate shape only if file present
# ---------------------------------------------------------------------------
def test_orion_data_path_configured():
    from config import settings

    assert settings.ORION_DATA_PATH.name == "orion_data.json"
    assert settings.ORION_DATA_PATH.parent == settings.DATA_DIR

    if not settings.ORION_DATA_PATH.exists():
        pytest.skip(
            f"orion_data.json not yet placed at {settings.ORION_DATA_PATH}. "
            "Drop the dataset in and rerun to validate its shape."
        )

    # File exists → enforce schema-level shape
    with settings.ORION_DATA_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert isinstance(data, list) and len(data) > 0, "orion_data.json must be a non-empty list"

    for i, entity in enumerate(data):
        assert isinstance(entity, dict), f"Entity #{i} is not an object"
        missing = REQUIRED_ENTITY_KEYS - set(entity.keys())
        assert not missing, f"Entity #{i} ({entity.get('entity_id', '?')}) missing keys: {missing}"


# ---------------------------------------------------------------------------
# 6. Core runtime dependencies importable (no model load, no network)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("module_name", ["numpy", "faiss", "sentence_transformers", "openai", "pytest"])
def test_core_dependencies_importable(module_name):
    importlib.import_module(module_name)