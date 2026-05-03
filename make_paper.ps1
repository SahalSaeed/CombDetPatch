<#
.SYNOPSIS
  One-shot rebuild of the CombDetPatch paper from the M3/M4 evaluation
  through the final PDF.

.DESCRIPTION
  Runs:
    0. Provider check     (warns if OPENAI_API_KEY missing -> mock LLM)
    1. Wipe data\llm_cache so cached answers are not reused
    2. M3 - RAG explanation on top-50 PrimeVul positives
    3. M4 - CoT patch generation on 50 CVEfixes-Python pairs
    4. Regenerate result tables (.csv + .tex) and figures (.png)
    5. Copy refreshed tables and figures into paper\
    6. Auto-update the headline numbers hard-coded in paper\main.tex
       from the new JSON summaries
    7. pdflatex + bibtex + pdflatex + pdflatex  ->  paper\main.pdf

.PARAMETER SkipLLM
  Skip steps 1-3 entirely. Use this when you only want to regenerate
  tables/figures/PDF from the existing CSV files.

.PARAMETER KeepCache
  Do not wipe data\llm_cache. Useful when iterating on prompts and you
  want OpenAI calls to be cached across runs.

.PARAMETER NoBuildPdf
  Skip the pdflatex passes. Use when LaTeX is not installed; output
  stops after the prose-update step.

.PARAMETER RagN
  Number of M3 samples to run. Defaults to 50.

.PARAMETER Python
  Override the Python interpreter. Defaults to "py -3.11", falling back
  to common install paths.

.EXAMPLE
  $env:OPENAI_API_KEY = "sk-..."
  .\make_paper.ps1

.EXAMPLE
  # rebuild PDF only, no LLM calls
  .\make_paper.ps1 -SkipLLM

.EXAMPLE
  # smaller M3 sample for a faster turn-around
  .\make_paper.ps1 -RagN 20
#>
[CmdletBinding()]
param(
    [switch]$SkipLLM,
    [switch]$KeepCache,
    [switch]$NoBuildPdf,
    [int]$RagN = 50,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

# ---------- Resolve Python 3.11 ---------------------------------------------
function Resolve-Python {
    param([string]$Override)
    if ($Override) { return $Override }
    if (Get-Command py -ErrorAction SilentlyContinue) { return "py -3.11" }
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "C:\Python311\python.exe",
        "C:\Program Files\Python311\python.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return "`"$c`"" }
    }
    throw "Python 3.11 not found. Pass -Python <full-path-to-python.exe>"
}
$py = Resolve-Python -Override $Python

# ---------- Stable env vars (Windows + faiss + transformers + torch) --------
$env:KMP_DUPLICATE_LIB_OK     = "TRUE"
$env:OMP_NUM_THREADS          = "1"
$env:TF_CPP_MIN_LOG_LEVEL     = "3"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONPATH               = $root

function Step {
    param([int]$N, [string]$Title)
    Write-Host ""
    Write-Host "=== [$N] $Title ===" -ForegroundColor Cyan
}

function Run-Py {
    param([string]$PyArgs)
    $cmd = "$py $PyArgs"
    Write-Host "  > $cmd" -ForegroundColor DarkGray
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "Python step failed: $PyArgs" }
}

# ---------- 0. Provider check ----------------------------------------------
Step 0 "Provider check"
if ($env:OPENAI_API_KEY -and $env:OPENAI_API_KEY.Length -gt 0) {
    Write-Host "  OPENAI_API_KEY is set; M3/M4 will call gpt-4o-mini" -ForegroundColor Green
} else {
    Write-Host "  OPENAI_API_KEY not set; M3/M4 will use deterministic mock" -ForegroundColor Yellow
}

# ---------- 1. Cache ---------------------------------------------------------
$cache = Join-Path $root "data\llm_cache"
if (-not $SkipLLM -and -not $KeepCache -and (Test-Path $cache)) {
    Step 1 "Clearing LLM cache"
    Remove-Item -Recurse -Force $cache
} else {
    Step 1 "Skipping cache clear"
}

# ---------- 2. M3 ------------------------------------------------------------
if ($SkipLLM) {
    Step 2 "Skipping M3 (-SkipLLM)"
} else {
    Step 2 "Running M3 (RAG explanation) on top-$RagN positives"
    Run-Py "src\run_rag_eval.py --preds results\tables\eval_primevul_test_combdetpatch_preds.json --n $RagN --name rag_primevul"
}

# ---------- 3. M4 ------------------------------------------------------------
if ($SkipLLM) {
    Step 3 "Skipping M4 (-SkipLLM)"
} else {
    Step 3 "Running M4 (CoT patch + Semgrep + BLEU/ROUGE)"
    Run-Py "src\run_patch_eval.py"
}

# ---------- 4. Tables + figures ----------------------------------------------
Step 4 "Regenerating tables and figures"
Run-Py "src\make_tables_figures.py"

# ---------- 5. Copy assets ---------------------------------------------------
Step 5 "Copying refreshed assets into paper\"
Copy-Item "results\figures\*.png" "paper\figures\" -Force
Copy-Item "results\tables\table_*.tex" "paper\tables\" -Force

# ---------- 6. Update prose numbers ------------------------------------------
Step 6 "Updating headline numbers in paper\main.tex"
Run-Py "scripts\update_paper_numbers.py"

# ---------- 7. Build PDF -----------------------------------------------------
if ($NoBuildPdf) {
    Step 7 "Skipping PDF build (-NoBuildPdf)"
    Write-Host "`nDone. Run latex manually in paper\ when ready." -ForegroundColor Green
    return
}

if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
    Write-Host "`npdflatex not on PATH; skipping PDF build." -ForegroundColor Yellow
    Write-Host "Install MiKTeX or TeX Live, or rerun with -NoBuildPdf." -ForegroundColor Yellow
    return
}

Step 7 "Building PDF (latex + bibtex + latex + latex)"
Push-Location paper
$prev = $ErrorActionPreference
$ErrorActionPreference = "Continue"   # don't treat pdflatex stderr as terminating
try {
    & cmd /c "pdflatex -interaction=nonstopmode -halt-on-error main.tex >nul 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed (exit $LASTEXITCODE)" }
    & cmd /c "bibtex main >nul 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed (exit $LASTEXITCODE)" }
    & cmd /c "pdflatex -interaction=nonstopmode -halt-on-error main.tex >nul 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed (exit $LASTEXITCODE)" }
    & cmd /c "pdflatex -interaction=nonstopmode -halt-on-error main.tex >nul 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed (exit $LASTEXITCODE)" }
} finally {
    $ErrorActionPreference = $prev
    Pop-Location
}

if (Test-Path "paper\main.pdf") {
    $size = [math]::Round((Get-Item "paper\main.pdf").Length / 1024, 1)
    Write-Host ""
    Write-Host "Done. paper\main.pdf ($size KB)" -ForegroundColor Green
} else {
    throw "PDF not generated"
}
