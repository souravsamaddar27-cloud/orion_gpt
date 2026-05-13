import json

from core.chunker import build_chunks

chunks = build_chunks()
print(f"Built {len(chunks)} chunks")
print(f"Keys per chunk: {sorted(chunks[0].keys())}")
print(f"Metadata keys:  {sorted(chunks[0]['metadata'].keys())}")

# Dump one chunk pretty-printed to see the final shape
print("\n--- First chunk (full) ---")
print(json.dumps(chunks[0], indent=2, ensure_ascii=False)[:1200])

# Sanity: every metadata entry has entity_id and chunk_index
missing = [c for c in chunks if "entity_id" not in c["metadata"] or "chunk_index" not in c["metadata"]]
print(f"\nChunks missing required metadata: {len(missing)}")