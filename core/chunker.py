"""
Wire the data loader and entity renderer into the final chunk list.

A "chunk" is a dict of:
    {"text": <rendered narrative>, "metadata": <filter/citation fields>}

In MVP each entity produces exactly one chunk (chunk_index=0). The
chunk_index field exists to allow future multi-chunk-per-entity splits
without a schema migration.

No file I/O. The CLI script in scripts/build_chunks.py owns writing to disk.
"""

from __future__ import annotations

from core.data_loader import load_entities
from core.entity_renderer import render_entity

# Metadata fields copied from each entity. Order matters only for readability
# of the on-disk JSON once the CLI serializes it.
_METADATA_FIELDS: tuple[str, ...] = (
    "entity_id",
    "entity_type",
    "name",
    "aliases",
    "owner",
    "source_document",
    "confidence",
    "_pipeline_status",
)


def _extract_metadata(entity: dict, chunk_index: int = 0) -> dict:
    """Pull the subset of entity fields that belong in chunk metadata."""
    meta: dict = {}
    for key in _METADATA_FIELDS:
        if key in entity:
            meta[key] = entity[key]
    meta["chunk_index"] = chunk_index
    return meta


def build_chunks(entities: list[dict] | None = None) -> list[dict]:
    """
    Build the list of embedding-ready chunks from entity records.

    Parameters
    ----------
    entities : list[dict] | None
        If None, calls ``load_entities()`` to read from disk.
        Pass a list to inject fixtures in tests.

    Returns
    -------
    list[dict]
        Each item has keys ``text`` (str) and ``metadata`` (dict).
        Order matches the input entity order.
    """
    if entities is None:
        entities = load_entities()

    chunks: list[dict] = []
    for entity in entities:
        text = render_entity(entity)
        metadata = _extract_metadata(entity, chunk_index=0)
        chunks.append({"text": text, "metadata": metadata})

    return chunks