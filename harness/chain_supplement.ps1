# Post hoc additions to the confirmatory replication (actreg2.confirm --supplement).
# Waits for the main chain to end, then runs: StarCoder2 sham at the transferred setting;
# Qwen-7B three edits with ActReg and its sham. NOT part of the design fixed in advance.
$py = "python"
$log = (Join-Path (Split-Path $PSScriptRoot -Parent) "chain_confirm.log")
$slog = (Join-Path (Split-Path $PSScriptRoot -Parent) "chain_supplement.log")
$env:ACTREG2_OUT = (Join-Path (Split-Path $PSScriptRoot -Parent) "runs_confirm")
$env:PYTHONUNBUFFERED = "1"
while (-not ((Get-Content $log -Raw -Encoding Unicode) -match "ALL DONE")) { Start-Sleep -Seconds 300 }
Start-Sleep -Seconds 120
Set-Location $PSScriptRoot
"=== supplement start $(Get-Date)" | Out-File -Append $slog
& $py -m actreg2.confirm --supplement *>> $slog
"=== supplement end $(Get-Date) EXIT=$LASTEXITCODE" | Out-File -Append $slog
