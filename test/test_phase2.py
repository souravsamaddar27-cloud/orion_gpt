"""
Phase 2 regression suite: data loader, entity renderer, chunker, CLI.

Offline only — no embedding, no FAISS, no LLM.

Run:
    pytest test/test_phase2.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import settings
from core.chunker import build_chunks
from core.data_loader import DataLoadError, load_entities
from core.entity_renderer import RenderError, render_entity, render_relationships


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_entities() -> list[dict]:
    """Load the real dataset once per module. Skip all tests if absent."""
    if not settings.ORION_DATA_PATH.exists():
        pytest.skip(f"orion_data.json not present at {settings.ORION_DATA_PATH}")
    return load_entities()


@pytest.fixture
def minimal_product() -> dict:
    """A hand-crafted minimal valid product entity for isolated tests."""
    return {
        "entity_id": "orion:product:test_product",
        "entity_type": "product",
        "name": "Test Product",
        "description": "A minimal valid product entity for unit testing.",
        "relationships": [],
        "source_document": "test fixture",
        "confidence": 1.0,
        "purpose": "Exists only so tests do not depend on real data.",
    }


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class TestDataLoader:
    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(DataLoadError, match="not found"):
            load_entities(tmp_path / "does_not_exist.json")

    def test_invalid_json_raises(self, tmp_path: Path):
        bad = tmp_path / "bad.json"
        bad.write_text("{ not valid json", encoding="utf-8")
        with pytest.raises(DataLoadError, match="Invalid JSON"):
            load_entities(bad)

    def test_top_level_not_list_raises(self, tmp_path: Path):
        bad = tmp_path / "dict.json"
        bad.write_text('{"entities": []}', encoding="utf-8")
        with pytest.raises(DataLoadError, match="JSON array"):
            load_entities(bad)

    def test_empty_list_raises(self, tmp_path: Path):
        bad = tmp_path / "empty.json"
        bad.write_text("[]", encoding="utf-8")
        with pytest.raises(DataLoadError, match="empty list"):
            load_entities(bad)

    def test_missing_required_key_raises(self, tmp_path: Path):
        bad = tmp_path / "incomplete.json"
        bad.write_text(json.dumps([{"entity_id": "x", "entity_type": "product"}]), encoding="utf-8")
        with pytest.raises(DataLoadError, match="missing required keys"):
            load_entities(bad)

    def test_unknown_entity_type_raises(self, tmp_path: Path, minimal_product: dict):
        bogus = {**minimal_product, "entity_type": "not_a_real_type"}
        bad = tmp_path / "bogus_type.json"
        bad.write_text(json.dumps([bogus]), encoding="utf-8")
        with pytest.raises(DataLoadError, match="unknown entity_type"):
            load_entities(bad)

    def test_relationships_not_list_raises(self, tmp_path: Path, minimal_product: dict):
        bogus = {**minimal_product, "relationships": "not a list"}
        bad = tmp_path / "bad_rels.json"
        bad.write_text(json.dumps([bogus]), encoding="utf-8")
        with pytest.raises(DataLoadError, match="relationships"):
            load_entities(bad)

    def test_happy_path(self, real_entities: list[dict]):
        assert len(real_entities) > 0
        assert all(isinstance(e, dict) for e in real_entities)
        assert all("entity_id" in e for e in real_entities)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class TestEntityRenderer:
    def test_unknown_type_raises(self, minimal_product: dict):
        bad = {**minimal_product, "entity_type": "unknown"}
        with pytest.raises(RenderError, match="No renderer"):
            render_entity(bad)

    def test_minimal_product_renders(self, minimal_product: dict):
        text = render_entity(minimal_product)
        assert text
        assert "Test Product" in text
        assert "Product" in text  # type label

    def test_every_real_entity_renders_non_empty(self, real_entities: list[dict]):
        for e in real_entities:
            text = render_entity(e)
            assert text, f"Empty render for {e['entity_id']}"
            assert len(text) >= 50, f"Suspiciously short render for {e['entity_id']}: {len(text)} chars"

    def test_name_always_in_rendered_text(self, real_entities: list[dict]):
        for e in real_entities:
            text = render_entity(e)
            assert e["name"] in text, f"Name missing from render of {e['entity_id']}"

    def test_no_raw_json_artifacts(self, real_entities: list[dict]):
        """Rendered prose must not leak list/dict brackets from sloppy templates."""
        for e in real_entities:
            text = render_entity(e)
            assert "{" not in text, f"Stray '{{' in render of {e['entity_id']}"
            assert "}" not in text, f"Stray '}}' in render of {e['entity_id']}"
            assert "[" not in text, f"Stray '[' in render of {e['entity_id']}"
            assert "]" not in text, f"Stray ']' in render of {e['entity_id']}"

    def test_no_double_spaces(self, real_entities: list[dict]):
        for e in real_entities:
            text = render_entity(e)
            assert "  " not in text, f"Double space in render of {e['entity_id']}"

    def test_anti_hallucination_markers_preserved(self, real_entities: list[dict]):
        """When source data has negative-responsibility fields, the rendered text must surface them."""
        for e in real_entities:
            text = render_entity(e)
            if e.get("non_responsibilities"):
                assert "NOT responsible" in text, (
                    f"{e['entity_id']}: non_responsibilities present in data but not in render"
                )
            if e.get("what_it_does_not_own"):
                assert "NOT own" in text, (
                    f"{e['entity_id']}: what_it_does_not_own present in data but not in render"
                )

    def test_relationships_prose_format(self, minimal_product: dict):
        entity = {
            **minimal_product,
            "relationships": [
                {"type": "enables", "target_id": "orion:product:other", "context": "some context"},
            ],
        }
        prose = render_relationships(entity)
        assert "Related to:" in prose
        assert "enables" in prose
        assert "orion:product:other" in prose
        assert "some context" in prose

    def test_empty_relationships_render_empty_string(self, minimal_product: dict):
        assert render_relationships(minimal_product) == ""


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class TestChunker:
    REQUIRED_METADATA_KEYS = {"entity_id", "entity_type", "name", "source_document", "confidence", "chunk_index"}

    def test_default_path_loads_from_disk(self, real_entities: list[dict]):
        chunks = build_chunks()
        assert len(chunks) == len(real_entities)

    def test_accepts_injected_entities(self, minimal_product: dict):
        chunks = build_chunks([minimal_product])
        assert len(chunks) == 1
        assert chunks[0]["metadata"]["entity_id"] == minimal_product["entity_id"]

    def test_chunk_shape(self, minimal_product: dict):
        [chunk] = build_chunks([minimal_product])
        assert set(chunk.keys()) == {"text", "metadata"}
        assert isinstance(chunk["text"], str) and chunk["text"]
        assert isinstance(chunk["metadata"], dict)

    def test_required_metadata_fields_present(self, minimal_product: dict):
        [chunk] = build_chunks([minimal_product])
        assert self.REQUIRED_METADATA_KEYS <= set(chunk["metadata"].keys())

    def test_chunk_index_is_zero_in_mvp(self, real_entities: list[dict]):
        for c in build_chunks(real_entities):
            assert c["metadata"]["chunk_index"] == 0

    def test_owner_omitted_when_absent(self, minimal_product: dict):
        # minimal_product has no 'owner' field (products are top-level)
        [chunk] = build_chunks([minimal_product])
        assert "owner" not in chunk["metadata"]

    def test_owner_preserved_when_present(self):
        component = {
            "entity_id": "orion:component:test",
            "entity_type": "component",
            "name": "Test Component",
            "description": "A minimal valid component entity for unit testing.",
            "owner": "orion:product:test_product",
            "responsibilities": ["do the thing"],
            "non_responsibilities": ["do other things"],
            "relationships": [],
            "source_document": "test fixture",
            "confidence": 1.0,
        }
        [chunk] = build_chunks([component])
        assert chunk["metadata"]["owner"] == "orion:product:test_product"


# ---------------------------------------------------------------------------
# CLI (end-to-end)
# ---------------------------------------------------------------------------

class TestBuildChunksCLI:
    def test_writes_valid_json_array(self, tmp_path: Path, real_entities: list[dict]):
        """End-to-end: invoke the CLI main() and verify the written file."""
        from scripts.build_chunks import main

        output = tmp_path / "chunks.json"
        rc = main(["--output", str(output)])
        assert rc == 0
        assert output.exists()

        with output.open("r", encoding="utf-8") as f:
            data = json.load(f)

        assert isinstance(data, list)
        assert len(data) == len(real_entities)
        for chunk in data:
            assert set(chunk.keys()) == {"text", "metadata"}
            assert "entity_id" in chunk["metadata"]