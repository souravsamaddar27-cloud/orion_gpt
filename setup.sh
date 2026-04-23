#!/usr/bin/env bash
# Bootstrap for macOS / Linux. Mirror of setup.ps1.
# Usage: ./setup.sh [--skip-tests] [--skip-index]
set -euo pipefail

SKIP_TESTS=0
SKIP_INDEX=0
for arg in "$@"; do
  case "$arg" in
    --skip-tests) SKIP_TESTS=1 ;;
    --skip-index) SKIP_INDEX=1 ;;
    *) echo "Unknown arg: $arg"; exit 1 ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }
ok()   { printf '    %s\n'   "$1"; }
fail() { printf 'FAIL: %s\n' "$1" >&2; exit 1; }

step "Checking Python"
command -v python3 >/dev/null 2>&1 || fail "python3 not found on PATH."
PYV=$(python3 -c 'import sys; print("{}.{}".format(sys.version_info[0], sys.version_info[1]))')
case "$PYV" in
  3.1[2-9]|3.[2-9][0-9]) ok "Python $PYV" ;;
  *) fail "Python 3.12+ required, found $PYV" ;;
esac

step "Checking Ollama"
command -v ollama >/dev/null 2>&1 || fail "Ollama not found. Install from https://ollama.com/download"
ok "ollama found at $(command -v ollama)"

step "Creating virtual environment (.venv)"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  ok "Created .venv"
else
  ok ".venv already exists, reusing"
fi
VENV_PY=".venv/bin/python"

step "Installing Python dependencies"
"$VENV_PY" -m pip install --upgrade pip >/dev/null
"$VENV_PY" -m pip install -r requirements.txt
ok "Dependencies installed"

step "Checking Ollama model: llama3.1:8b"
if ! ollama list 2>/dev/null | grep -q "llama3.1:8b"; then
  ok "Pulling llama3.1:8b (~4.9GB, one-time)..."
  ollama pull llama3.1:8b
fi
ok "llama3.1:8b is available"

step "Checking dataset at data/orion_data.json"
if [ ! -f "data/orion_data.json" ]; then
  if [ -f "plan/entity_template.json" ]; then
    cp "plan/entity_template.json" "data/orion_data.json"
    ok "Seeded data/orion_data.json from plan/entity_template.json (8 sample entities)."
    ok "Replace with real dataset when available, then re-run."
  else
    fail "data/orion_data.json missing and no fallback."
  fi
else
  ok "Dataset present"
fi

if [ "$SKIP_INDEX" -eq 0 ]; then
  step "Building chunks.json"
  "$VENV_PY" -m scripts.build_chunks
  step "Building FAISS index (first run downloads ~550MB gte-base-en-v1.5)"
  "$VENV_PY" -m scripts.build_index
else
  ok "Skipping index build (--skip-index)"
fi

if [ "$SKIP_TESTS" -eq 0 ]; then
  step "Running full test suite"
  "$VENV_PY" -m pytest test/ -q
else
  ok "Skipping tests (--skip-tests)"
fi

printf '\nSetup complete.\n'
printf 'Start a chat session:\n'
printf '    source .venv/bin/activate\n'
printf '    python -m scripts.chat --verbose\n'
