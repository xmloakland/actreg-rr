@echo off
REM chain4 order, each step retried up to 3 times (a transient CUDA error stopped qwen3b at 03:01).
cd /d <root>\actreg_rr\harness
call :step "--models qwen3b"
call :step "--phase ksweep --models qwen3b"
call :step "--models qwen7b"
call :step "--phase ksweep --models qwen7b"
call :step "--models sc2_3b"
call :step "--phase ksweep --models sc2_3b"
call :step "--models granite3b"
call :step "--phase ksweep --models granite3b"
echo chain5 finished >> <root>\actreg_rr\indep_runs\chain5.log
goto :eof
:step
for /L %%i in (1,1,3) do (
  <home>\miniconda3\python.exe -u -m actreg2.indep --run %~1 >> <root>\actreg_rr\indep_runs\chain5.log 2>&1 && goto :eof
  echo [chain5] step %~1 failed, attempt %%i >> <root>\actreg_rr\indep_runs\chain5.log
  timeout /t 30 /nobreak >NUL
)
goto :eof
