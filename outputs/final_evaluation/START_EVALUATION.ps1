$ErrorActionPreference = 'Stop'
$projectDir = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$pythonExe = Join-Path $projectDir '.venv-gpu/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
Push-Location $projectDir
try {
    & $pythonExe -u (Join-Path $PSScriptRoot 'continue_evaluation.py')
    if ($LASTEXITCODE -ne 0) { throw "Evaluation stopped with exit code $LASTEXITCODE. Saved results are preserved; see outputs/final_evaluation/logs." }
} finally { Pop-Location }
