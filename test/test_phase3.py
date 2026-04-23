"""
Phase 3 regression suite: embedder, index builder, retriever.

Tests assert CONTRACTS (shape, dtype, determinism, integrity, round-trip),
not retrieval quality on the fixture — that's noisy on 8 chunks by design
and will be revisited when real data arrives.

Offline: embedder downloads the model on first run, reuses the local cache
afterwards. No LLM, no network after first model pull.

Run:
    pytest test/test_phase3.py -v
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import faiss
import numpy as np
import pytest

from config import settings
from retrieval import retriever as retriever_mod
from retrieval.embedder import EMBEDDING_DIM, embed, get_model
from retrieval.index_builder import build_index
from retrieval.retriever import RetrievedChunk, RetrieverError, retrieve


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sample_chunks() -> list[dict]:
    """Small hand-crafted chunk set with clearly distinct topics."""
    return [
        {
            "text": "The Orion platform centralizes identity, security, and audit capabilities.",
            "metadata": {
                "entity_id": "orion:product:orion",
                "entity_type": "product",
                "name": "Orion",
                "source_document": "test",
                "confidence": 1.0,
                "chunk_index": 0,
            },
        },
        {
            "text": "Clinical sessions bind every device interaction to a bounded clinician episode.",
            "metadata": {
                "entity_id": "orion:data_concept:clinical_session",
                "entity_type": "data_concept",
                "name": "Clinical Session",
                "source_document": "test",
                "confidence": 1.0,
                "chunk_index": 0,
            },
        },
        {
            "text": "The Edge Safety Enforcement Module halts unsafe operations locally at the edge.",
            "metadata": {
                "entity_id": "orion:component:edge_safety_enforcement_module",
                "entity_type": "component",
                "name": "Edge Safety Enforcement Module",
                "source_document": "test",
                "confidence": 1.0,
                "chunk_index": 0,
            },
        },
    ]


@pytest.fixture
def built_index(tmp_path: Path, sample_chunks: list[dict]) -> tuple[Path, Path]:
    """Build a fresh index + metadata pair in a temp directory."""
    index_path = tmp_path / "faiss.index"
    meta_path = tmp_path / "faiss_meta.json"
    build_index(chunks=sample_chunks, index_path=index_path, meta_path=meta_path)
    return index_path, meta_path


@pytest.fixture
def reset_retriever_cache(monkeypatch):
    """Reset the retriever's module-level singleton between tests."""
    monkeypatch.setattr(retriever_mod, "_INDEX", None)
    monkeypatch.setattr(retriever_mod, "_META", None)
    yield
    monkeypatch.setattr(retriever_mod, "_INDEX", None)
    monkeypatch.setattr(retriever_mod, "_META", None)


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------

class TestEmbedder:
    def test_single_string_returns_2d_array(self):
        v = embed("hello world")
        assert v.shape == (1, EMBEDDING_DIM)
        assert v.dtype == np.float32

    def test_batch_input(self):
        v = embed(["a", "b", "c"])
        assert v.shape == (3, EMBEDDING_DIM)

    def test_empty_input_returns_empty_shape(self):
        v = embed([])
        assert v.shape == (0, EMBEDDING_DIM)
        assert v.dtype == np.float32

    def test_vectors_are_unit_normalized(self):
        v = embed(["some text", "other text", "third text"])
        norms = np.linalg.norm(v, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_deterministic(self):
        v1 = embed("identical input")
        v2 = embed("identical input")
        np.testing.assert_array_equal(v1, v2)

    def test_contiguous_float32(self):
        v = embed("hello")
        assert v.flags["C_CONTIGUOUS"]
        assert v.dtype == np.float32

    def test_get_model_returns_loaded_singleton(self):
        m1 = get_model()
        m2 = get_model()
        assert m1 is m2


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

class TestIndexBuilder:
    def test_writes_both_files(self, built_index: tuple[Path, Path]):
        index_path, meta_path = built_index
        assert index_path.exists() and index_path.stat().st_size > 0
        assert meta_path.exists() and meta_path.stat().st_size > 0

    def test_index_ntotal_matches_chunks(
        self, built_index: tuple[Path, Path], sample_chunks: list[dict]
    ):
        index = faiss.read_index(str(built_index[0]))
        assert index.ntotal == len(sample_chunks)
        assert index.d == EMBEDDING_DIM

    def test_metadata_header_stamps(
        self, built_index: tuple[Path, Path], sample_chunks: list[dict]
    ):
        with built_index[1].open("r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["model"] == settings.EMBEDDING_MODEL_NAME
        assert meta["dim"] == EMBEDDING_DIM
        assert meta["metric"] == settings.FAISS_METRIC
        assert meta["count"] == len(sample_chunks)
        assert len(meta["chunks"]) == len(sample_chunks)

    def test_missing_chunk_file_raises(self, tmp_path: Path):
        # chunks=None -> tries default path; override via monkeypatch isn't needed,
        # we simply call with an obviously-absent file via the private loader path.
        from retrieval.index_builder import _load_chunks_json
        with pytest.raises(FileNotFoundError):
            _load_chunks_json(tmp_path / "nope.json")

    def test_malformed_chunk_rejected(self, tmp_path: Path):
        from retrieval.index_builder import _load_chunks_json
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps([{"text": "x"}]), encoding="utf-8")  # missing 'metadata'
        with pytest.raises(ValueError, match="not a valid chunk"):
            _load_chunks_json(bad)

    def test_empty_chunk_list_rejected(self, tmp_path: Path):
        from retrieval.index_builder import _load_chunks_json
        empty = tmp_path / "empty.json"
        empty.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="non-empty"):
            _load_chunks_json(empty)

    def test_non_ip_metric_rejected(
        self, tmp_path: Path, sample_chunks: list[dict], monkeypatch
    ):
        monkeypatch.setattr(settings, "FAISS_METRIC", "l2")
        with pytest.raises(ValueError, match="FAISS_METRIC"):
            build_index(
                chunks=sample_chunks,
                index_path=tmp_path / "x.index",
                meta_path=tmp_path / "x_meta.json",
            )


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class TestRetriever:
    def _point_settings_at(self, monkeypatch, index_path: Path, meta_path: Path) -> None:
        monkeypatch.setattr(settings, "FAISS_INDEX_PATH", index_path)
        monkeypatch.setattr(settings, "FAISS_META_PATH", meta_path)

    def test_empty_query_raises(
        self, built_index: tuple[Path, Path], monkeypatch, reset_retriever_cache
    ):
        self._point_settings_at(monkeypatch, *built_index)
        with pytest.raises(ValueError):
            retrieve("")
        with pytest.raises(ValueError):
            retrieve("   ")

    def test_zero_top_k_raises(
        self, built_index: tuple[Path, Path], monkeypatch, reset_retriever_cache
    ):
        self._point_settings_at(monkeypatch, *built_index)
        with pytest.raises(ValueError):
            retrieve("anything", top_k=0)

    def test_missing_index_raises(self, tmp_path: Path, monkeypatch, reset_retriever_cache):
        self._point_settings_at(monkeypatch, tmp_path / "nope.index", tmp_path / "nope_meta.json")
        with pytest.raises(RetrieverError, match="not found"):
            retrieve("anything")

    def test_model_mismatch_raises(
        self, built_index: tuple[Path, Path], monkeypatch, reset_retriever_cache
    ):
        # Tamper with the header to simulate a model mismatch.
        index_path, meta_path = built_index
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["model"] = "some-other-model"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f)

        self._point_settings_at(monkeypatch, index_path, meta_path)
        with pytest.raises(RetrieverError, match="model"):
            retrieve("anything")

    def test_self_retrieval_row_zero_score_one(
        self,
        built_index: tuple[Path, Path],
        sample_chunks: list[dict],
        monkeypatch,
        reset_retriever_cache,
    ):
        self._point_settings_at(monkeypatch, *built_index)
        results = retrieve(sample_chunks[0]["text"], top_k=3)
        assert results, "expected at least one result"
        assert results[0].row_id == 0
        assert results[0].score > 0.99
        assert results[0].metadata["entity_id"] == sample_chunks[0]["metadata"]["entity_id"]

    def test_top_k_capped_at_corpus_size(
        self, built_index: tuple[Path, Path], monkeypatch, reset_retriever_cache
    ):
        self._point_settings_at(monkeypatch, *built_index)
        # Ask for more than we have; the list must never exceed ntotal.
        results = retrieve("clinical session", top_k=100)
        assert len(results) <= 3  # sample_chunks has 3 entries

    def test_result_shape_and_types(
        self, built_index: tuple[Path, Path], monkeypatch, reset_retriever_cache
    ):
        self._point_settings_at(monkeypatch, *built_index)
        results = retrieve("anything", top_k=2)
        for r in results:
            assert isinstance(r, RetrievedChunk)
            assert isinstance(r.score, float)
            assert isinstance(r.rank, int)
            assert isinstance(r.row_id, int)
            assert isinstance(r.text, str) and r.text
            assert isinstance(r.metadata, dict)
            assert "entity_id" in r.metadata

    def test_retrieved_chunk_is_frozen(self):
        c = RetrievedChunk(score=1.0, rank=0, row_id=0, text="x", metadata={})
        with pytest.raises(FrozenInstanceError):
            c.score = 0.5  # type: ignore[misc]