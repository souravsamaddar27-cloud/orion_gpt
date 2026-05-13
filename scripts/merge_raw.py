"""
CLI: merge all raw entity JSON files into data/orion_data.json.

Walks data/raw/<entity_type>/*.json, validates each entity has the required
keys, and writes the combined array to the output path. Skips the
data/raw/index/ directory (contains pipeline metadata, not entities).

Run:
    python -m scripts.merge_raw
    python -m scripts.merge_raw --output path/to/orion_data.json

Exits 0 on success, 1 on validation errors.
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


RAW_DIR: Path = settings.DATA_DIR / "raw"
DEFAULT_OUTPUT: Path = settings.ORION_DATA_PATH

# Subdirectories to skip (not entity files).
SKIP_DIRS: frozenset[str] = frozenset({"index"})


def _collect_entity_files(raw_dir: Path) -> list[Path]:
    """Return sorted list of all .json files under raw_dir, skipping SKIP_DIRS."""
    files: list[Path] = []
    for subdir in sorted(raw_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if subdir.name in SKIP_DIRS:
            continue
        for f in sorted(subdir.glob("*.json")):
            files.append(f)
    return files


def _validate_entity(entity: dict, source: Path) -> list[str]:
    """Return a list of validation errors (empty = valid)."""
    errors: list[str] = []
    missing = REQUIRED_KEYS - entity.keys()
    if missing:
        errors.append(f"  missing keys: {sorted(missing)}")
    etype = entity.get("entity_type", "")
    if etype and etype not in ALLOWED_ENTITY_TYPES:
        errors.append(f"  unknown entity_type: {etype!r}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge raw entity files into orion_data.json.")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Output path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DIR,
        help=f"Raw entity directory (default: {RAW_DIR})",
    )
    args = parser.parse_args(argv)

    if not args.raw_dir.exists():
        print(f"[ERROR] Raw directory not found: {args.raw_dir}", file=sys.stderr)
        return 1

    start = time.perf_counter()
    files = _collect_entity_files(args.raw_dir)

    if not files:
        print(f"[ERROR] No .json files found under {args.raw_dir}", file=sys.stderr)
        return 1

    entities: list[dict] = []
    errors: list[str] = []

    for f in files:
        try:
            with f.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as e:
            errors.append(f"{f.name}: {e}")
            continue

        if not isinstance(data, dict):
            errors.append(f"{f.name}: top-level is not a JSON object")
            continue

        file_errors = _validate_entity(data, f)
        if file_errors:
            errors.append(f"{f.name}:\n" + "\n".join(file_errors))
            continue

        entities.append(data)

    if errors:
        print(f"[WARN] {len(errors)} file(s) had validation issues:", file=sys.stderr)
        for e in errors[:10]:
            print(f"  {e}", file=sys.stderr)
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more", file=sys.stderr)

    if not entities:
        print("[ERROR] No valid entities found.", file=sys.stderr)
        return 1

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(entities, f, ensure_ascii=False, indent=2)

    elapsed = time.perf_counter() - start
    by_type = Counter(e["entity_type"] for e in entities)
    type_breakdown = ", ".join(f"{k}={v}" for k, v in sorted(by_type.items()))

    print("-" * 60)
    print(f"Merged {len(entities)} entities into {args.output}")
    print(f"  By type:    {type_breakdown}")
    print(f"  Skipped:    {len(errors)} file(s) with errors")
    print(f"  Elapsed:    {elapsed:.3f}s")
    print("-" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
