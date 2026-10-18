# Confirmatory replication of the selection rule (actreg2.confirm). Resumable: rerun to continue.
# Writes only to <repo>\runs_confirm. Exit code 3 = stopped on the hour budget.
param([double]$MaxHours = 140)
$py = "python"
$out = (Join-Path (Split-Path $PSScriptRoot -Parent) "runs_confirm")
$log = (Join-Path (Split-Path $PSScriptRoot -Parent) "chain_confirm.log")
$env:ACTREG2_OUT = $out
$env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
"=== confirm start $(Get-Date)" | Out-File -Append -Encoding utf8 $log
& $py -m actreg2.confirm --run-all --max-hours $MaxHours *>> $log
$code = $LASTEXITCODE
& $py -m actreg2.confirm --report *>> $log
"=== confirm end $(Get-Date) EXIT=$code" | Out-File -Append -Encoding utf8 $log
exit $code
