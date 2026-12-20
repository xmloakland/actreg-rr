@echo off
REM Single lane, fresh processes (restart 00:21 after the parallel attempt left the process slow).
cd /d <root>\actreg_rr\harness
python -u -m actreg2.indep --run --models qwen3b sc2_3b qwen7b >> <root>\actreg_rr\indep_runs\chain3.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models qwen7b qwen3b sc2_3b >> <root>\actreg_rr\indep_runs\chain3.log 2>&1
python -u -m actreg2.indep --run --models granite3b >> <root>\actreg_rr\indep_runs\chain3.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models granite3b >> <root>\actreg_rr\indep_runs\chain3.log 2>&1
echo chain3 finished >> <root>\actreg_rr\indep_runs\chain3.log
