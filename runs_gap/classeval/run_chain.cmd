@echo off
rem G1 detached job: smoke re-run with the tagged code, then the held-out run (DESIGN.md "Run").
cd /d <root>\actreg_rr\harness
<home>\miniconda3\envs\actreg2\python.exe -X utf8 -m actreg2.gap_classeval_confirm --split smoke --subset timing --models qwen3b --run-name smoke_tagged > <root>\actreg_rr\runs_gap\classeval\chain_smoke.out 2>&1
<home>\miniconda3\envs\actreg2\python.exe -X utf8 -m actreg2.gap_classeval_confirm --split heldout --max-hours 5 > <root>\actreg_rr\runs_gap\classeval\chain_heldout.out 2>&1
echo chain END heldout exit %ERRORLEVEL% >> <root>\actreg_rr\runs_gap\classeval\chain_heldout.out
