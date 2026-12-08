param([string]$BasePython = 'python')
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$Environment = Join-Path $ProjectRoot '.venv-gpu'
if (Test-Path -LiteralPath $Environment) { throw 'Refusing to modify an existing .venv-gpu; inspect or choose a fresh environment manually.' }
Push-Location $ProjectRoot
try {
    & $BasePython -m venv $Environment
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
    $ProjectPython = Join-Path $Environment 'Scripts/python.exe'
    & $ProjectPython -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed' }
    & $ProjectPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed' }
    & $ProjectPython code/preflight.py --require-cuda --output outputs/gpu_preflight.json
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
    Write-Host 'GPU environment prepared. No dataset/model weights were downloaded and no training was started.'
} finally { Pop-Location }

