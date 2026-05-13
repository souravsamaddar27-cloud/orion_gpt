"""
CLI: build data/chunks.json from data/orion_data.json.

Run:
    python -m scripts.build_chunks
    python -m scripts.build_chunks --output path/to/chunks.json

Exits 0 on success, 1 on any data-plane error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from config import settings
from core.chunker import build_chunks
from core.data_loader import DataLoadError
from core.entity_renderer import RenderError


DEFAULT_OUTPUT: Path = settings.DATA_DIR / "chunks.json"


def _write_chunks(chunks: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)


def _print_summary(chunks: list[dict], output: Path, elapsed: float) -> None:
    by_type = Counter(c["metadata"]["entity_type"] for c in chunks)
    size_kb = output.stat().st_size / 1024
    type_breakdown = ", ".join(f"{k}={v}" for k, v in sorted(by_type.items()))

    print("-" * 60)
    print(f"Wrote {len(chunks)} chunks to {output}")
    print(f"  Size:       {size_kb:.1f} KB")
    print(f"  By type:    {type_breakdown}")
    print(f"  Elapsed:    {elapsed:.3f}s")
    print("-" * 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Orion chunk file for embedding.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    start = time.perf_counter()
    try:
        chunks = build_chunks()
    except (DataLoadError, RenderError) as e:
        print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    _write_chunks(chunks, args.output)
    _print_summary(chunks, args.output, elapsed=time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())