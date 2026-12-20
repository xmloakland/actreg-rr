@echo off
REM Amendment A3 order: per model core then sweep; qwen3b, qwen7b, sc2_3b, granite3b.
cd /d <root>\actreg_rr\harness
python -u -m actreg2.indep --run --models qwen3b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models qwen3b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --models qwen7b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models qwen7b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --models sc2_3b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models sc2_3b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --models granite3b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models granite3b >> <root>\actreg_rr\indep_runs\chain4.log 2>&1
echo chain4 finished >> <root>\actreg_rr\indep_runs\chain4.log
