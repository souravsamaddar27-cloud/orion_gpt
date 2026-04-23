<#
.SYNOPSIS
    Bootstrap the orion-gpt development environment on Windows.

.DESCRIPTION
    From a clean clone, this script:
      1. Verifies Python 3.12+ and Ollama are installed.
      2. Creates a .venv and installs Python dependencies.
      3. Pulls the llama3.1:8b Ollama model if missing.
      4. Seeds data/orion_data.json from plan/entity_template.json if missing,
         so the pipeline is runnable before real data is shared.
      5. Builds chunks.json and the FAISS index.
      6. Runs the full test suite to verify a working install.

    The first run embeds ~550MB of gte-base-en-v1.5 weights into the
    HuggingFace cache (~/.cache/huggingface). Subsequent runs are instant.

.EXAMPLE
    .\setup.ps1
    .\setup.ps1 -SkipTests
    .\setup.ps1 -SkipIndex      # just install deps, do not build artifacts
#>

param(
    [switch]$SkipTests,
    [switch]$SkipIndex
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Write-OK($msg)   { Write-Host "    $msg"   -ForegroundColor Green }
function Write-Warn2($msg){ Write-Host "    $msg"   -ForegroundColor Yellow }
function Fail($msg)       { Write-Host "FAIL: $msg" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------------------
# 1. Prerequisites
# ---------------------------------------------------------------------------
Write-Step "Checking Python"
try {
    $pyVersion = (& python --version) 2>&1
    if ($pyVersion -notmatch "Python 3\.(1[2-9]|[2-9]\d)") {
        Fail "Python 3.12+ required, found: $pyVersion"
    }
    Write-OK $pyVersion
} catch {
    Fail "Python not found on PATH. Install from https://www.python.org/downloads/"
}

Write-Step "Checking Ollama"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Fail "Ollama not found on PATH. Install from https://ollama.com/download"
}
Write-OK "ollama found at $($ollama.Source)"

# ---------------------------------------------------------------------------
# 2. Virtual environment + deps
# ---------------------------------------------------------------------------
Write-Step "Creating virtual environment (.venv)"
if (-not (Test-Path ".venv")) {
    python -m venv .venv
    Write-OK "Created .venv"
} else {
    Write-OK ".venv already exists, reusing"
}

$venvPython = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Fail "Expected venv python at $venvPython but it's missing."
}

Write-Step "Installing Python dependencies"
& $venvPython -m pip install --upgrade pip | Out-Null
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "pip install failed" }
Write-OK "Dependencies installed"

# ---------------------------------------------------------------------------
# 3. Ollama model
# ---------------------------------------------------------------------------
Write-Step "Checking Ollama model: llama3.1:8b"
$models = & ollama list 2>&1
if ($models -notmatch "llama3\.1:8b") {
    Write-Warn2 "Model not found, pulling llama3.1:8b (~4.9GB, one-time)..."
    & ollama pull llama3.1:8b
    if ($LASTEXITCODE -ne 0) { Fail "ollama pull failed" }
}
Write-OK "llama3.1:8b is available"

# ---------------------------------------------------------------------------
# 4. Seed dataset if real data hasn't arrived yet
# ---------------------------------------------------------------------------
Write-Step "Checking dataset at data/orion_data.json"
if (-not (Test-Path "data/orion_data.json")) {
    if (Test-Path "plan/entity_template.json") {
        Copy-Item "plan/entity_template.json" "data/orion_data.json"
        Write-Warn2 "Seeded data/orion_data.json from plan/entity_template.json (8 sample entities)."
        Write-Warn2 "Replace it with the real dataset when available, then re-run this script."
    } else {
        Fail "data/orion_data.json missing and plan/entity_template.json not found as fallback."
    }
} else {
    Write-OK "Dataset present"
}

# ---------------------------------------------------------------------------
# 5. Build chunks + FAISS index
# ---------------------------------------------------------------------------
if (-not $SkipIndex) {
    Write-Step "Building chunks.json"
    & $venvPython -m scripts.build_chunks
    if ($LASTEXITCODE -ne 0) { Fail "build_chunks failed" }

    Write-Step "Building FAISS index (first run downloads ~550MB gte-base-en-v1.5)"
    & $venvPython -m scripts.build_index
    if ($LASTEXITCODE -ne 0) { Fail "build_index failed" }
} else {
    Write-Warn2 "Skipping index build (-SkipIndex)"
}

# ---------------------------------------------------------------------------
# 6. Test suite
# ---------------------------------------------------------------------------
if (-not $SkipTests) {
    Write-Step "Running full test suite"
    & $venvPython -m pytest test/ -q
    if ($LASTEXITCODE -ne 0) { Fail "Tests failed" }
} else {
    Write-Warn2 "Skipping tests (-SkipTests)"
}

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Start a chat session:" -ForegroundColor Green
Write-Host "    .\.venv\Scripts\Activate.ps1"
Write-Host "    python -m scripts.chat --verbose"
