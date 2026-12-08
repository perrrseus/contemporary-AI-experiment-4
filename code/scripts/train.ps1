param(
    [Parameter(Mandatory=$true)][ValidateSet('gru','transformer','gru_attention')][string]$Model,
    [Parameter(Mandatory=$true)][string]$RunName,
    [Parameter(Mandatory=$true)][ValidateSet('new','resume')][string]$Mode,
    [string]$Config,
    [string]$Python,
    [ValidateSet('cpu','cuda')][string]$Device
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (-not $Python) {
    $Python = Join-Path $ProjectRoot '.venv-gpu/Scripts/python.exe'
    if (-not (Test-Path -LiteralPath $Python)) { $Python = Join-Path $ProjectRoot '.venv/Scripts/python.exe' }
}
if (-not (Test-Path -LiteralPath $Python)) { throw 'Create a project virtual environment first.' }
$TrainArgs = @((Join-Path $ProjectRoot 'code/train.py'), '--model', $Model, '--run-name', $RunName, '--mode', $Mode)
if ($Config) { $TrainArgs += @('--config', $Config) }
if ($Device) { $TrainArgs += @('--device', $Device) }
Push-Location $ProjectRoot
try {
    & $Python @TrainArgs
    if ($LASTEXITCODE -ne 0) { throw "Training exited with status $LASTEXITCODE; inspect latest.pt and train.log." }
} finally { Pop-Location }

