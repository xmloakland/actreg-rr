$py = "python"
$slog = (Join-Path (Split-Path $PSScriptRoot -Parent) "chain_supplement.log")
$env:ACTREG2_OUT = (Join-Path (Split-Path $PSScriptRoot -Parent) "runs_confirm")
$env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
"=== supplement start $(Get-Date)" | Out-File -Append $slog
& $py -m actreg2.confirm --supplement *>> $slog
"=== supplement end $(Get-Date) EXIT=$LASTEXITCODE" | Out-File -Append $slog
