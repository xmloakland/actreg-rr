# Paper 2 confirmatory queue (plan §7.1), after Stage-1 in-principle acceptance.
# Runs blocks 1 -> 4 in priority order within a time budget, then stops cleanly. A block
# that stops on the budget ends the night: the next block never starts while an earlier
# one is incomplete. Rerun every night; finished jobs are skipped.
#   .\run_queue.ps1 -MaxHours 12
param([double]$MaxHours = 12, [string]$Python = "python")
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path ..\runs | Out-Null
$log = "..\runs\queue.log"
$start = Get-Date

foreach ($block in @("1", "2", "3", "4")) {
    $left = $MaxHours - ((Get-Date) - $start).TotalHours
    if ($left -le 0.1) { break }
    Write-Host ("=== block {0}, {1:N1} h left in tonight's budget ===" -f $block, $left)
    & $Python -m actreg2.run --block $block --max-hours $left 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -eq 3) { Write-Host "block $block stopped on the budget; resume tomorrow"; break }
    if ($LASTEXITCODE -ne 0) { Write-Host "block $block stopped with an error; see $log"; exit 1 }
}
& $Python -m actreg2.run --status
