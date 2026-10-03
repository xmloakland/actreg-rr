# EXPLORATORY follow-up queue for paper 2 (actreg2.nextexp): learning rate, real data, locus.
# Not part of the registered confirmatory design. Writes only to ACTREG2_OUT
# (default <repo>\runs_next); never to the confirmatory runs\ tree. Resumable: rerun to continue.
#   .\run_next.ps1 -MaxHours 8                          # priorities 1 -> 3 in order
#   .\run_next.ps1 -MaxHours 8 -Priority 1              # only the learning-rate experiment
#   .\run_next.ps1 -Python python
param([double]$MaxHours = 12, [string]$Python = "python", [int]$Priority = 0,
      [string]$Out = "")
Set-Location $PSScriptRoot
if ($Out -eq "") { $Out = Join-Path (Split-Path $PSScriptRoot -Parent) "runs_next" }
$env:ACTREG2_OUT = $Out
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = Join-Path $Out "next.log"

$prio = @()
if ($Priority -gt 0) { $prio = @("--priority", "$Priority") }
& $Python -m actreg2.nextexp --dry-run @prio 2>&1 | Tee-Object -FilePath $log -Append
& $Python -m actreg2.nextexp --max-hours $MaxHours @prio 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
if ($code -eq 3) { Write-Host "stopped on the budget; rerun to continue" }
elseif ($code -ne 0) { Write-Host "stopped with an error ($code); see $log" }
& $Python -m actreg2.nextexp --status
& $Python -m actreg2.nextexp --report 2>&1 | Tee-Object -FilePath $log -Append
exit $code
