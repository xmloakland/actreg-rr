# Second confirmatory round, Qwen-7B only (actreg2.confirm2). Resumable: rerun to continue.
$py = "python"
$log = "D:\actreg_rr_locus\chain_confirm2.log"
$env:ACTREG2_OUT = "D:\actreg_rr_locus\runs_confirm2"
$env:PYTHONUNBUFFERED = "1"
Set-Location D:\actreg_rr_locus\harness
"=== confirm2 start $(Get-Date)" | Out-File -Append $log
& $py -m actreg2.confirm2 --run --max-hours 60 *>> $log
"=== confirm2 end $(Get-Date) EXIT=$LASTEXITCODE" | Out-File -Append $log
