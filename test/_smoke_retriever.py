from retrieval.retriever import retrieve, warm_up

# Optional: preload so the first query doesn't pay load cost.
warm_up()

queries = [
    "How does session management work in Orion?",
    "What enforces device safety at the edge?",
    "Why was a hybrid edge-cloud architecture chosen?",
    "Can CareLink Network program devices?",
    "Tell me about identity and authorization.",
]

for q in queries:
    print(f"\n--- QUERY: {q!r} ---")
    results = retrieve(q, top_k=3)
    for r in results:
        print(f"  rank={r.rank}  score={r.score:.3f}  "
              f"{r.metadata['entity_type']:<13}  {r.metadata['name']}")