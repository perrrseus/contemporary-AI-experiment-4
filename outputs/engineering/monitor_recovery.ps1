$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $root
while ($true) {
    $state = Get-Content outputs/suite/suite_summary.json -Raw -Encoding utf8 | ConvertFrom-Json
    $p = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
    $record = @{time=(Get-Date -Format o);pid=$state.pid;private_bytes=$p.PrivateMemorySize64;working_set=$p.WorkingSet64;suite_status=$state.status;t1=($state.runs | Where-Object id -eq 'T1').status;t2=($state.runs | Where-Object id -eq 'T2').status}
    $record | ConvertTo-Json -Compress | Add-Content outputs/engineering/recovery_memory_timeline.jsonl -Encoding utf8
    if (!$p -or $state.status -eq 'failed' -or $record.t2 -eq 'running') { break }
    Start-Sleep -Seconds 30
}
