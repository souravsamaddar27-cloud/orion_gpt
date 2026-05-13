import json
import tempfile
from pathlib import Path

import faiss
import numpy as np

from config import settings
from retrieval.embedder import EMBEDDING_DIM
from retrieval.index_builder import build_index

# Use a temp dir so we don't touch the real data/ files yet.
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    index_path = tmp_path / "faiss.index"
    meta_path  = tmp_path / "faiss_meta.json"

    # Load real chunks from disk and pass them in (no production-path writes).
    with (settings.DATA_DIR / "chunks.json").open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    written_index, written_meta = build_index(
        chunks=chunks,
        index_path=index_path,
        meta_path=meta_path,
    )

    print(f"index file   -> {written_index} ({written_index.stat().st_size} bytes)")
    print(f"meta  file   -> {written_meta}  ({written_meta.stat().st_size} bytes)")

    # Round-trip: re-load the index and confirm shape + ntotal.
    index = faiss.read_index(str(written_index))
    print(f"index loaded -> ntotal={index.ntotal}, d={index.d}")
    assert index.ntotal == len(chunks)
    assert index.d == EMBEDDING_DIM

    # Round-trip: re-load meta and verify header stamps.
    with written_meta.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    print(f"meta  header -> model={meta['model']}, dim={meta['dim']}, "
          f"metric={meta['metric']}, count={meta['count']}")
    assert meta["dim"] == EMBEDDING_DIM
    assert meta["count"] == len(chunks)
    assert len(meta["chunks"]) == index.ntotal

    # Sanity self-search: embed the index's own first chunk and search.
    # The closest match must be the chunk itself (score ~1.0).
    from retrieval.embedder import embed
    q = embed(chunks[0]["text"])           # (1, 768)
    scores, ids = index.search(q, k=3)
    print(f"self-search  -> ids={ids[0].tolist()}, scores={scores[0].round(4).tolist()}")
    assert ids[0, 0] == 0, "first chunk must retrieve itself as #1"
    assert scores[0, 0] > 0.99, f"self-similarity should be ~1.0, got {scores[0,0]}"

    print("\nALL CHECKS PASSED")