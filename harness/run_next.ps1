# EXPLORATORY follow-up queue for paper 2 (actreg2.nextexp): learning rate, real data, locus
# (priorities 1-3, qwen3b), E2 per-model lambda x lr (4) and E3 depth / multi-layer edits (5).
# Not part of the registered confirmatory design. Writes only to ACTREG2_OUT
# (default <repo>\runs_next); never to the confirmatory runs\ tree. Resumable: rerun to continue.
#   .\run_next.ps1 -MaxHours 8                          # priorities 1 -> 5 in order
#   .\run_next.ps1 -MaxHours 8 -Priority 1              # only the learning-rate experiment
#   .\run_next.ps1 -MaxHours 12 -Priority 4,5           # E2 then E3
#   .\run_next.ps1 -Priority 3 -SeedsPerCell 3:6        # the locus cells at 6 seeds, not 12
#   .\run_next.ps1 -Python python
param([double]$MaxHours = 12, [string]$Python = "python", [string[]]$Priority = @(),
      [string]$SeedsPerCell = "", [string]$Out = "")
Set-Location $PSScriptRoot
if ($Out -eq "") { $Out = Join-Path (Split-Path $PSScriptRoot -Parent) "runs_next" }
$env:ACTREG2_OUT = $Out
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = Join-Path $Out "next.log"

# -Priority accepts 4 | 4,5 | "4,5" | "4 5"; 0 or nothing means every priority
$list = @(($Priority -join ",") -split "[,\s]+" | Where-Object { $_ -ne "" -and $_ -ne "0" })
$prio = @()
if ($list.Count -gt 0) { $prio = @("--priority") + $list }
if ($SeedsPerCell -ne "") { $prio += @("--seeds-per-cell", $SeedsPerCell) }
& $Python -m actreg2.nextexp --dry-run @prio 2>&1 | Tee-Object -FilePath $log -Append
& $Python -m actreg2.nextexp --max-hours $MaxHours @prio 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
if ($code -eq 3) { Write-Host "stopped on the budget; rerun to continue" }
elseif ($code -ne 0) { Write-Host "stopped with an error ($code); see $log" }
$st = @()
if ($SeedsPerCell -ne "") { $st = @("--seeds-per-cell", $SeedsPerCell) }
& $Python -m actreg2.nextexp --status @st
& $Python -m actreg2.nextexp --report 2>&1 | Tee-Object -FilePath $log -Append
exit $code
