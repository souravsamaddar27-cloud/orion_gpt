"""
CLI: build data/faiss.index + data/faiss_meta.json from data/chunks.json.

Run:
    python -m scripts.build_index
    python -m scripts.build_index --index path/to/faiss.index --meta path/to/faiss_meta.json

Exits 0 on success, 1 on a known data error (missing/malformed input).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import settings
from retrieval.index_builder import build_index


DEFAULT_CHUNKS: Path = settings.DATA_DIR / "chunks.json"
DEFAULT_INDEX:  Path = settings.FAISS_INDEX_PATH
DEFAULT_META:   Path = settings.FAISS_META_PATH


def _staleness_warning(chunks_path: Path) -> None:
    """Warn if chunks.json is older than the source dataset."""
    src = settings.ORION_DATA_PATH
    if not (chunks_path.exists() and src.exists()):
        return
    if chunks_path.stat().st_mtime < src.stat().st_mtime:
        print(
            f"[WARN] {chunks_path.name} is older than {src.name}. "
            f"Consider rerunning `python -m scripts.build_chunks` first.",
            file=sys.stderr,
        )


def _overwrite_note(path: Path) -> None:
    if path.exists():
        old_kb = path.stat().st_size / 1024
        print(f"[INFO] Overwriting existing {path.name} ({old_kb:.1f} KB)")


def _print_summary(index_path: Path, meta_path: Path, elapsed: float) -> None:
    idx_kb  = index_path.stat().st_size / 1024
    meta_kb = meta_path.stat().st_size  / 1024
    print("-" * 60)
    print(f"Index:    {index_path}  ({idx_kb:.1f} KB)")
    print(f"Metadata: {meta_path}   ({meta_kb:.1f} KB)")
    print(f"Elapsed:  {elapsed:.2f}s")
    print("-" * 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the FAISS index from chunks.json.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS,
                        help=f"Input chunks file (default: {DEFAULT_CHUNKS})")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX,
                        help=f"Output FAISS index path (default: {DEFAULT_INDEX})")
    parser.add_argument("--meta", type=Path, default=DEFAULT_META,
                        help=f"Output metadata sidecar (default: {DEFAULT_META})")
    args = parser.parse_args(argv)

    _staleness_warning(args.chunks)
    _overwrite_note(args.index)
    _overwrite_note(args.meta)

    # Inject the chunk path: build_index() defaults to settings.DATA_DIR/'chunks.json'
    # but the user may have passed --chunks explicitly. Load once, hand off the list.
    if args.chunks != DEFAULT_CHUNKS:
        # Load via the library's loader so shape validation runs.
        from retrieval.index_builder import _load_chunks_json
        try:
            chunks = _load_chunks_json(args.chunks)
        except (FileNotFoundError, ValueError) as e:
            print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
            return 1
    else:
        chunks = None  # let build_index use its default

    start = time.perf_counter()
    try:
        index_path, meta_path = build_index(
            chunks=chunks,
            index_path=args.index,
            meta_path=args.meta,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    _print_summary(index_path, meta_path, elapsed=time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())