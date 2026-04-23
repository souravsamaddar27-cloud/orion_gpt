from core.topic_memory import ConversationWindow
from generation.llm_client import generate
from generation.prompt_builder import build_prompt
from retrieval.retriever import retrieve

query = "What is the Edge Safety Enforcement Module and what is it NOT responsible for?"

chunks = retrieve(query, top_k=5)
print(f"Retrieved {len(chunks)} chunks:")
for c in chunks:
    print(f"  rank={c.rank}  score={c.score:.3f}  {c.metadata['name']}")

prompt = build_prompt(query=query, chunks=chunks, window=ConversationWindow())
print(f"\nPrompt stats: {prompt.stats}")

print("\n--- LLM RESPONSE ---")
answer = generate(prompt.messages)
print(answer)