# G3 rank study: completion addendum (written 2026-11-05 before any completion GPU job; tag rank-completion-v1)

DESIGN.md (tag rank-design-v1) is unchanged and still governs. This addendum closes the two holes that
DEVIATIONS.md items 1, 2 and 7 left, so that the study is reported as run to its frozen design. No analysis
rule, margin, interval level, bootstrap setting (B = 10000, seed 20261103), prediction or verdict rule
changes. Nothing below was chosen after looking at completion results; none exist at the time of writing.

## What runs, and why

(A) **Budget cut.** The first run stopped on budget (END exit=3, log logs/gap_rank_20261105-011102.log)
with 6 planned jobs of the neighbour row not run: qwen3b, lr 3e-4, seed 701 of the r4 and r32 (alpha = 2r)
trainings and their 4 T cells (neutral and directive). They are run now, exactly as planned (same keys,
same code path), into this study's trees. Command:
`python -m actreg2.gap_rank --run --cells-from ../runs_gap/rank/completion_cells_A.json --max-hours 1.5`
(cells qwen3b.r4.lr0.0003 and qwen3b.r32.lr0.0003; jobs already done are skipped by the resumable runner).

(B) **The reproduction gate's fail action, applied in full.** The gate failed on its base part only
(repro/gate.json: base qwen3b directive identical on 35 of 36 tasks; the r8 part reproduced bit-for-bit).
DESIGN.md's fail action reads: "all 7 r8 trainings and 14 T cells are rerun in this study's tree and used
in the contrasts; K's r8 values are reported beside them, not in them; a failing base part also reruns the
base cells". The first run applied it per part (base rerun, r8 still read from K's tree). It is now applied
literally: the 7 r8 trainings that were read from runs_factors (qwen3b 1e-4 s700/701, qwen3b 3e-4
s700/701, sc2_3b 3e-4 s700/701/702) and their 14 T cells are trained and evaluated again in this study's
trees under K's keys: adapters <root>\actreg_gap\rank\<model>\, sidecars and cells runs_gap/rank/<model>/.
The gate's own reruns of seed 700 (in repro/) are not reused: the text says "rerun in this study's tree".
The qwen3b r8 1e-4 s702 cell was already trained in this tree and is not rerun. The base cells were
already rerun in this tree by the first run and are not rerun again. Command (after (A)):
`python -m actreg2.gap_rank --run --rerun-r8 --max-hours 1.5`.

Prior cost (`--status --rerun-r8`): 9 trainings and 18 T cells, about 0.96 GPU-hours for (A) and (B).
GPU lock protocol of gap_rank.py (<root>\gpu_lock, deferral to runs_gap/classeval/RUN_PENDING) unchanged.

## Analysis (unchanged rules; new reading)

`python -m actreg2.gap_rank_completion --out ../runs_gap/rank/report_completion.json` runs the frozen
report (`gap_rank_report.evaluate`, unchanged) with K's r8 cells not read: every contrast that involves
r8 (R1's rate-step mean, R3, R4, the scale arm's r32(scale 1) - r8 contrast and its manipulation check,
R5's edit norms and Spearman, the order check, the cell means) uses the rerun r8 cells. R2 compares
r4/r16/r32 with the (already rerun) base cells, as before; its r8 row (known, no verdict) now uses the
rerun r8 cells. K's stored r8 values (T neutral pass, T directive joint, final edit norm, and the gate's
per-task agreement and loss-trace comparison against each rerun) are reported beside the contrasts, not
in them. Every verdict and interval of the earlier report (report.json) is listed beside the new one,
with the verdicts that changed. New files only: report_completion.json/.md; report.json/.md and every
earlier result stay as they are.

## Code change (minimal; default behaviour is that of rank-design-v1)

- `gap_rank.py`: flag `--rerun-r8`: K's r8 cells are not shared whatever the gate record says
  (`gap_rank_jobs.SHARE` off), so the runner trains and evaluates them in this tree; the log's GATE line
  says so. Without the flag the runner behaves as before.
- `gap_rank_report.py`: `reading(gate, rerun_r8=False)`; with `rerun_r8` K's r8 cells are not read. A
  cell K's tree holds is read from K's tree whenever it is shared (before: the new tree was searched
  first; the two orders were equivalent while no K-keyed r8 cell existed in the new tree). This keeps
  the earlier report reproducible after the completion run puts K-keyed r8 cells into the new tree.
  Checked before the run: the default report regenerated with the changed code equals report.json
  except the harness_commit field (and report.md identical). `k_r8_beside` also fills when the r8 cells
  are not shared; the R2 r8 row's role label names which r8 cells it uses.
- New `gap_rank_completion.py` (the completion report above). New tests
  `harness/tests/test_gap_rank_completion.py` (default vs rerun reading, the completion report on a
  synthetic tree, its refusal when a rerun r8 file is missing, and `--rerun-r8` end to end on the tiny
  model: the default shares r8, the flag reruns it in the new tree under K's keys and writes nothing into
  the shared tree).

## Not changed, stated

The two untracked files in harness/ (mailer_log.txt, temperature_log.txt; not code, not imported) still
make the runner's START line say "harness has uncommitted changes"; the launcher records
`git status --porcelain -- harness` beside the log so the flag is explained. The neighbour row stays
exploratory (R1, neighbour contrasts). If the completion run itself is cut on budget, (A) has priority
and the report states which cells are missing (the completion report refuses to run while any rerun r8
file is missing).
