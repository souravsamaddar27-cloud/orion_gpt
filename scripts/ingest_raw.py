"""
CLI: merge per-entity JSON files under data/raw/<type>/*.json into a single
flat array at data/orion_data.json (the file our Phase 2 loader expects).

Layout expected:
    data/raw/
        capability/*.json
        component/*.json
        constraint/*.json
        data_concept/*.json
        decision/*.json
        problem/*.json
        product/*.json
        workflow/*.json
        index/              <-- pipeline metadata, skipped

Each file must be a single JSON object with fields:
    entity_id, entity_type, name, description, relationships,
    source_document, confidence

Rules:
    * Only folders whose name matches an allowed entity_type are ingested.
    * `index/` (and any other non-matching folder) is skipped with a warning.
    * A file's `entity_type` must match its parent folder; mismatches are rejected.
    * Duplicate `entity_id`s are rejected (loud failure — fix the source).

Run:
    python -m scripts.ingest_raw
    python -m scripts.ingest_raw --raw-dir data/raw --output data/orion_data.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from config import settings
from core.data_loader import ALLOWED_ENTITY_TYPES, REQUIRED_KEYS


DEFAULT_RAW_DIR: Path = settings.DATA_DIR / "raw"
DEFAULT_OUTPUT: Path = settings.ORION_DATA_PATH


class IngestError(Exception):
    """Raised on any structural problem while merging raw entity files."""


def _load_one(path: Path, expected_type: str) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            entity = json.load(f)
    except json.JSONDecodeError as e:
        raise IngestError(f"Invalid JSON in {path}: {e}") from e

    if not isinstance(entity, dict):
        raise IngestError(f"{path}: expected a JSON object, got {type(entity).__name__}.")

    missing = REQUIRED_KEYS - entity.keys()
    if missing:
        raise IngestError(f"{path}: missing required fields: {sorted(missing)}")

    actual_type = entity["entity_type"]
    if actual_type != expected_type:
        raise IngestError(
            f"{path}: entity_type='{actual_type}' does not match folder '{expected_type}'."
        )

    return entity


def ingest(raw_dir: Path) -> list[dict]:
    """Walk raw_dir, validate every file, return a deduplicated list of entities."""
    if not raw_dir.exists():
        raise IngestError(f"Raw data directory not found: {raw_dir}")

    entities: list[dict] = []
    seen: dict[str, Path] = {}
    skipped_dirs: list[str] = []

    for subdir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if subdir.name not in ALLOWED_ENTITY_TYPES:
            skipped_dirs.append(subdir.name)
            continue

        for file in sorted(subdir.glob("*.json")):
            entity = _load_one(file, expected_type=subdir.name)
            eid = entity["entity_id"]
            if eid in seen:
                raise IngestError(
                    f"Duplicate entity_id '{eid}' in {file} "
                    f"(already seen in {seen[eid]})."
                )
            seen[eid] = file
            entities.append(entity)

    if skipped_dirs:
        print(f"[ingest] skipped non-entity folders: {', '.join(skipped_dirs)}")

    if not entities:
        raise IngestError(f"No entity files found under {raw_dir}.")

    return entities


def _write(entities: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(entities, f, ensure_ascii=False, indent=2)


def _print_summary(entities: list[dict], output: Path, elapsed: float) -> None:
    by_type = Counter(e["entity_type"] for e in entities)
    size_kb = output.stat().st_size / 1024
    breakdown = ", ".join(f"{k}={v}" for k, v in sorted(by_type.items()))

    print("-" * 60)
    print(f"Wrote {len(entities)} entities to {output}")
    print(f"  Size:     {size_kb:.1f} KB")
    print(f"  By type:  {breakdown}")
    print(f"  Elapsed:  {elapsed:.3f}s")
    print("-" * 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge data/raw/**/*.json into orion_data.json.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                        help=f"Source directory (default: {DEFAULT_RAW_DIR}).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Destination file (default: {DEFAULT_OUTPUT}).")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    try:
        entities = ingest(args.raw_dir)
        _write(entities, args.output)
    except IngestError as e:
        print(f"[ingest] ERROR: {e}", file=sys.stderr)
        return 1

    _print_summary(entities, args.output, time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
