$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo

if (-not (Test-Path ".venv")) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } else {
        throw "Python 3 was not found on PATH."
    }
}

$Python = Join-Path $Repo ".venv\Scripts\python.exe"
& $Python -m note_router --data-dir .data --inbox inbox init

Write-Host ""
Write-Host "Initialized Handwritten Note Router." -ForegroundColor Green
Write-Host "Optional: install Pillow for image preprocessing:" -ForegroundColor DarkGray
Write-Host "  .\.venv\Scripts\python.exe -m pip install Pillow" -ForegroundColor DarkGray
Write-Host "If Tesseract is installed, ensure 'tesseract --version' works." -ForegroundColor DarkGray
