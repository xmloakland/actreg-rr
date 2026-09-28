# Paper 2 pilot (plan §8): about 5 GPU-hours on one RTX 3090. Resumable: rerun to continue.
#   .\run_pilot.ps1                      # uses `python` on PATH
#   .\run_pilot.ps1 -Python C:\...\python.exe
param([string]$Python = "python")
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path ..\runs | Out-Null
$log = "..\runs\pilot.log"

& $Python -m actreg2.preflight
if ($LASTEXITCODE -ne 0) { Write-Host "Preflight failed; fix it before spending GPU time."; exit 1 }

foreach ($item in @("sd", "decode", "f2feas", "f2grad", "f2calib", "rq3calib", "fitcheck")) {
    Write-Host "=== pilot item $item ==="
    & $Python -m actreg2.pilot --item $item 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Write-Host "pilot item $item failed; see $log"; exit 1 }
}
& $Python -m actreg2.pilot --report 2>&1 | Tee-Object -FilePath $log -Append
Write-Host "Pilot done. Next: review runs\pilot_report.json, then  python -m actreg2.freeze"
