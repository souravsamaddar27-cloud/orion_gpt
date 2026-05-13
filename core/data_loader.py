"""
Load and structurally validate Orion entity records.

Single responsibility: turn the JSON file at settings.ORION_DATA_PATH into
a list[dict] ready for the renderer. Fails loudly on missing/malformed data
so Phase 3 never silently embeds garbage.

No rendering, no embedding, no network.
"""

from __future__ import annotations

import json
from pathlib import Path

from config import settings

# Fields every entity must have, per plan/entity_template.json "required" block.
# Type-specific required fields (e.g. a product's "purpose") are NOT checked
# here — structural validation only. Phase 2.2 renderer will surface missing
# type-specific fields naturally via KeyError if they're needed.
REQUIRED_KEYS: frozenset[str] = frozenset({
    "entity_id",
    "entity_type",
    "name",
    "description",
    "relationships",
    "source_document",
    "confidence",
})

# Closed set of entity_type values from plan/entity_template.json discriminator.
ALLOWED_ENTITY_TYPES: frozenset[str] = frozenset({
    "product", "component", "capability", "workflow",
    "decision", "constraint", "data_concept", "problem",
})


class DataLoadError(Exception):
    """Raised when the Orion dataset cannot be loaded or is structurally invalid."""


def load_entities(path: Path | None = None) -> list[dict]:
    """
    Read and structurally validate the Orion entity dataset.

    Parameters
    ----------
    path : Path | None
        Optional override. Defaults to ``settings.ORION_DATA_PATH``.

    Returns
    -------
    list[dict]
        Validated entity records. Order matches the source file.

    Raises
    ------
    DataLoadError
        If the file is missing, not valid JSON, not a list, or any entity is
        missing required keys / has an unknown entity_type.
    """
    data_path = path or settings.ORION_DATA_PATH

    if not data_path.exists():
        raise DataLoadError(
            f"Dataset not found at {data_path}. "
            "Place your entity JSON there before running Phase 2."
        )

    try:
        with data_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise DataLoadError(f"Invalid JSON in {data_path}: {e}") from e

    if not isinstance(data, list):
        raise DataLoadError(
            f"{data_path} must contain a JSON array at the top level, "
            f"got {type(data).__name__}."
        )

    if len(data) == 0:
        raise DataLoadError(f"{data_path} is an empty list; no entities to load.")

    # Structural validation — one entity at a time, report the first bad one.
    for i, entity in enumerate(data):
        _validate_entity(entity, index=i, source=data_path)

    return data


def _validate_entity(entity: object, *, index: int, source: Path) -> None:
    """Structural check for a single entity. Raises DataLoadError on failure."""
    if not isinstance(entity, dict):
        raise DataLoadError(
            f"{source}: entity at index {index} is not a JSON object "
            f"(got {type(entity).__name__})."
        )

    missing = REQUIRED_KEYS - entity.keys()
    if missing:
        raise DataLoadError(
            f"{source}: entity at index {index} "
            f"(entity_id={entity.get('entity_id', '<missing>')!r}) "
            f"missing required keys: {sorted(missing)}."
        )

    etype = entity["entity_type"]
    if etype not in ALLOWED_ENTITY_TYPES:
        raise DataLoadError(
            f"{source}: entity at index {index} "
            f"(entity_id={entity['entity_id']!r}) has unknown entity_type "
            f"{etype!r}. Allowed: {sorted(ALLOWED_ENTITY_TYPES)}."
        )

    if not isinstance(entity["relationships"], list):
        raise DataLoadError(
            f"{source}: entity at index {index} "
            f"(entity_id={entity['entity_id']!r}) "
            f"'relationships' must be a list, got {type(entity['relationships']).__name__}."
        )