from core.topic_memory import ConversationWindow
from generation.prompt_builder import build_prompt
from retrieval.retriever import retrieve

chunks = retrieve("What is Orion?", top_k=3)

window = ConversationWindow(maxlen=2)
window.append("Hello", "Hi, ask me about Orion.")
window.append("What is it?", "Orion is a platform...")

prompt = build_prompt(query="How does authorization work?", chunks=chunks, window=window)

print(f"--- stats: {prompt.stats} ---")
print(f"\n=== MESSAGES ({len(prompt.messages)}) ===")
for m in prompt.messages:
    print(f"\n--- role: {m['role']} ---")
    print(m["content"][:1200])
    if len(m["content"]) > 1200:
        print(f"... [truncated, total {len(m['content'])} chars]")