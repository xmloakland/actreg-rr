# Confirmatory replication of the selection rule (actreg2.confirm). Resumable: rerun to continue.
# Writes only to D:\actreg_rr_locus\runs_confirm. Exit code 3 = stopped on the hour budget.
param([double]$MaxHours = 140)
$py = "python"
$out = "D:\actreg_rr_locus\runs_confirm"
$log = "D:\actreg_rr_locus\chain_confirm.log"
$env:ACTREG2_OUT = $out
$env:PYTHONUNBUFFERED = "1"
Set-Location D:\actreg_rr_locus\harness
"=== confirm start $(Get-Date)" | Out-File -Append -Encoding utf8 $log
& $py -m actreg2.confirm --run-all --max-hours $MaxHours *>> $log
$code = $LASTEXITCODE
& $py -m actreg2.confirm --report *>> $log
"=== confirm end $(Get-Date) EXIT=$code" | Out-File -Append -Encoding utf8 $log
exit $code
