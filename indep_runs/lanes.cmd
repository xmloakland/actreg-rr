@echo off
REM Lane orchestration for amendment A1. Lane B (3B models, no lock) and lane A (lock holder).
if "%1"=="B" goto laneB
cd /d <root>\actreg_rr\harness
python -u -m actreg2.indep --run --models granite3b >> <root>\actreg_rr\indep_runs\laneA.log 2>&1
:waitB
if exist <root>\actreg_rr\indep_runs\laneB.done goto qwen7b
timeout /t 60 /nobreak >NUL
goto waitB
:qwen7b
python -u -m actreg2.indep --run --models qwen7b >> <root>\actreg_rr\indep_runs\laneA.log 2>&1
python -u -m actreg2.indep --run --phase ksweep --models granite3b qwen7b >> <root>\actreg_rr\indep_runs\laneA.log 2>&1
echo laneA finished >> <root>\actreg_rr\indep_runs\laneA.log
goto :eof
:laneB
cd /d <root>\actreg_rr\harness
python -u -m actreg2.indep --run --no-lock --models qwen3b sc2_3b >> <root>\actreg_rr\indep_runs\laneB.log 2>&1
python -u -m actreg2.indep --run --no-lock --phase ksweep --models qwen3b sc2_3b >> <root>\actreg_rr\indep_runs\laneB.log 2>&1
echo done > <root>\actreg_rr\indep_runs\laneB.done
