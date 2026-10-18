# Second confirmatory round, Qwen-7B only (actreg2.confirm2). Resumable: rerun to continue.
$py = "python"
$log = (Join-Path (Split-Path $PSScriptRoot -Parent) "chain_confirm2.log")
$env:ACTREG2_OUT = (Join-Path (Split-Path $PSScriptRoot -Parent) "runs_confirm2")
$env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
"=== confirm2 start $(Get-Date)" | Out-File -Append $log
& $py -m actreg2.confirm2 --run --max-hours 60 *>> $log
"=== confirm2 end $(Get-Date) EXIT=$LASTEXITCODE" | Out-File -Append $log
