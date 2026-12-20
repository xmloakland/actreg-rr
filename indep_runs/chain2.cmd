@echo off
REM Single-lane chain after the parallel attempt was stopped (00:10): wait for the running lane-B core
REM process (qwen3b, sc2_3b), then qwen7b core, the sweeps (qwen7b, qwen3b, sc2_3b), granite3b core last.
:wait
tasklist /FI "PID eq 28064" | find "28064" >NUL
if not errorlevel 1 (timeout /t 60 /nobreak >NUL & goto wait)
cd /d <root>\actreg_rr\harness
python -u -m actreg2.indep --run --models qwen7b >> <root>\actreg_rr\indep_runs\chain2.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models qwen7b qwen3b sc2_3b >> <root>\actreg_rr\indep_runs\chain2.log 2>&1
python -u -m actreg2.indep --run --models granite3b >> <root>\actreg_rr\indep_runs\chain2.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models granite3b >> <root>\actreg_rr\indep_runs\chain2.log 2>&1
echo chain2 finished >> <root>\actreg_rr\indep_runs\chain2.log
