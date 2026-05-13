# Orion GPT

A conversational RAG system for the Orion medical-device platform, built on LLaMA 3.1 8B (via Ollama), `gte-base-en-v1.5` embeddings, and FAISS for vector retrieval.

## Prerequisites

- **Python 3.12+** — https://www.python.org/downloads/
- **Ollama** — https://ollama.com/download
- ~7 GB free disk space (Ollama model + embedding weights)

## Quick start (fresh clone)

### Windows (PowerShell)

```powershell
git clone <repo-url>
cd orion-gpt
.\setup.ps1
```

### macOS / Linux

```bash
git clone <repo-url>
cd orion-gpt
chmod +x setup.sh
./setup.sh
```

The setup script verifies prerequisites, creates a `.venv`, installs Python dependencies, pulls `llama3.1:8b` through Ollama, seeds a sample dataset so the pipeline is runnable immediately, builds the FAISS index, and runs the test suite.

First run takes ~10 minutes (model downloads). Subsequent runs take seconds.

## Using the system

```powershell
.\.venv\Scripts\Activate.ps1           # Windows
source .venv/bin/activate              # macOS/Linux

python -m scripts.chat --verbose       # interactive REPL
pytest test/ -v                        # full regression suite
```

### REPL commands

- `/reset` — clear topic memory and conversation window
- `/quit` — exit

## Real data

The real Orion dataset is not committed. When you receive it:

1. Place it at `data/orion_data.json`.
2. Rebuild artifacts:
   ```powershell
   python -m scripts.build_chunks
   python -m scripts.build_index
   ```
3. Start the REPL.

If the file is missing, `setup.ps1` falls back to the 8 sample entities in `plan/entity_template.json` so the pipeline can still be exercised.

## What is and is not in git

**Committed:** all source code, tests, config, sample schema in `plan/`, setup scripts.

**Not committed** (see `.gitignore`): `.venv/`, Python caches, IDE settings, `.env`, log files, and the generated RAG artifacts (`data/chunks.json`, `data/faiss.index`, `data/faiss_meta.json`) plus the real dataset at `data/orion_data.json` — all rebuildable from source or shared out-of-band.

## Project layout

```
config/         settings and keyword tables
core/           data loading, rendering, intent, memory, orchestration
retrieval/      embedder, FAISS index builder, retriever
generation/     prompt builder, LLM client
scripts/        CLI entry points (build_chunks, build_index, chat)
test/           pytest regression suite (runs offline; LLM is mocked)
data/           generated artifacts + dataset (gitignored)
plan/           design docs and sample schema
```
