# One-command setup of Brain SWAT on a new Windows laptop.
#
#   git clone https://github.com/Prodyun/TwoHemisphereBrainModel2.git
#   cd TwoHemisphereBrainModel2
#   git checkout real-hcp-brain
#   powershell -ExecutionPolicy Bypass -File scripts\setup_new_laptop.ps1            # code + small data (~10 min)
#   powershell -ExecutionPolicy Bypass -File scripts\setup_new_laptop.ps1 -OpenData  # also the ~34 GB open datasets
#
# Data is never stored on GitHub (the repo is public; HCP terms forbid sharing it). This script downloads or
# rebuilds everything that can be fetched without a login. HCP pilot fMRI needs the owner's own BALSA login (see
# docs/new_laptop.md). Safe to re-run: finished steps are skipped.
param([switch]$OpenData)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Run($exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "failed: $exe $($argv -join ' ')" }
}

Step "1/6 Python environment (.venv)"
if (-not (Test-Path .venv\Scripts\python.exe)) {
    $py = (Get-Command py -ErrorAction SilentlyContinue)
    if ($py) { Run py @("-3", "-m", "venv", ".venv") } else { Run python @("-m", "venv", ".venv") }
}
$PY = ".venv\Scripts\python.exe"
Run $PY @("-m", "pip", "install", "--upgrade", "pip")
Run $PY @("-m", "pip", "install", "-e", ".[dev]")

Step "2/6 Real HCP group brain (ENIGMA Toolbox, ~4 MB, no login)"
if (-not (Test-Path data\raw\enigma\*)) { Run $PY @("scripts/fetch_enigma_data.py") } else { "already there" }
if (-not (Test-Path data\processed\hcp_brain.npz)) { Run $PY @("scripts/prepare_hcp.py") } else { "already there" }

Step "3/6 Per-area data: Glasser atlas, genes, receptors (~125 MB, no login)"
Run $PY @("scripts/fetch_area_data.py")
if (-not (Test-Path data\processed\area_atlas.npz)) { Run $PY @("scripts/prepare_area_atlas.py") } else { "already there" }

Step "4/6 HCP pilot fMRI (subject A/B; needs the owner's BALSA login)"
if (Test-Path data\raw\hcp\*) {
    if (-not (Test-Path data\processed\subject_fc.npz)) { Run $PY @("scripts/process_fmri.py") } else { "already there" }
} else {
    Write-Host "Not found. Optional: download it as described in docs/new_laptop.md, then re-run this script." -ForegroundColor Yellow
    Write-Host "Everything except the fMRI fit check works without it."
}

Step "5/6 Open datasets (ARC, ds004504 EEG, Siena, IXI, ENIGMA maps, fsaverage)"
if ($OpenData) { Run $PY @("scripts/fetch_open_data.py") }
else { "skipped (add -OpenData to download ~34 GB into external/; resumable)" }

Step "6/6 Quick check"
Run $PY @("-m", "pytest", "-q", "tests/test_night_tools.py")
if (-not (Test-Path data\processed\help_model.joblib)) {
    Write-Host "No AI Help Predictor yet: the explorer runs, without the 'AI chance' tiles." -ForegroundColor Yellow
    Write-Host "Copy results\ and data\processed\help_model.joblib from the old laptop (docs/new_laptop.md),"
    Write-Host "or rebuild overnight: python scripts/build_help_dataset.py, then python scripts/train_help_model.py --save-main"
}
Write-Host "`nDone. Start the explorer:  .venv\Scripts\python.exe scripts\explore.py" -ForegroundColor Green
