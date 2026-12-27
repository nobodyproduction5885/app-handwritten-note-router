$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Python = Join-Path $Repo ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "py"; $ArgsPrefix = @("-3") } else { $ArgsPrefix = @() }
& $Python @ArgsPrefix -m unittest discover -s tests -p "test_*.py" -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Python @ArgsPrefix -m compileall -q note_router tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Validation passed." -ForegroundColor Green
