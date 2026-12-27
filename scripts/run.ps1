$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Python = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Run .\scripts\first_run.ps1 first." }
& $Python -m note_router --data-dir .data --inbox inbox run --open
