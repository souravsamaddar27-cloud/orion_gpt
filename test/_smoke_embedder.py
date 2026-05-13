import time

import numpy as np

from retrieval.embedder import EMBEDDING_DIM, embed, get_model

print(f"EMBEDDING_DIM = {EMBEDDING_DIM}")

t0 = time.perf_counter()
model = get_model()  # first call: downloads + loads (slow); subsequent: instant
print(f"Model loaded in {time.perf_counter() - t0:.2f}s: {type(model).__name__}")

# Single-string input -> 2D output
v_one = embed("How does session management work?")
print(f"single-string  -> shape={v_one.shape}, dtype={v_one.dtype}")

# Batch input
v_many = embed([
    "How does session management work?",
    "What is the edge safety enforcement module?",
    "Pizza is delicious.",
])
print(f"batch          -> shape={v_many.shape}, dtype={v_many.dtype}")

# Normalization sanity: every row should have norm ~1.0
norms = np.linalg.norm(v_many, axis=1)
print(f"row norms      -> {norms.round(4).tolist()}")

# Determinism: same input twice -> identical vectors
v_a = embed("identical input")
v_b = embed("identical input")
print(f"deterministic  -> max abs diff = {np.abs(v_a - v_b).max():.2e}")

# Semantic sanity: related queries should be more similar than unrelated ones
ip_related   = float(v_many[0] @ v_many[1])  # both about Orion
ip_unrelated = float(v_many[0] @ v_many[2])  # session vs pizza
print(f"related IP     -> {ip_related:.3f}")
print(f"unrelated IP   -> {ip_unrelated:.3f}")
print(f"related > unrelated? {ip_related > ip_unrelated}")