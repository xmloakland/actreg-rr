$py = "python"
$slog = "D:\actreg_rr_locus\chain_supplement.log"
$env:ACTREG2_OUT = "D:\actreg_rr_locus\runs_confirm"
$env:PYTHONUNBUFFERED = "1"
Set-Location D:\actreg_rr_locus\harness
"=== supplement start $(Get-Date)" | Out-File -Append $slog
& $py -m actreg2.confirm --supplement *>> $slog
"=== supplement end $(Get-Date) EXIT=$LASTEXITCODE" | Out-File -Append $slog
