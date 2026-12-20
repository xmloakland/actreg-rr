# G3 rank study: deviations and run record

Run: `python -m actreg2.gap_rank --run --max-hours 3`, tag rank-design-v1 (04f6bed); log
logs/gap_rank_20261105-011102.log. Started on the GPU 2026-11-05 08:01 after G1 released <root>\gpu_lock.
END exit=3 (stopped on budget, the designed clean stop): 76 of 82 new jobs done, 6 not run, 21 shared.
Report: `python -m actreg2.gap_rank_report --out ../runs_gap/rank/report.json` (code unchanged since the
tag), report.json/.md.

1. Reproduction gate failed on the base part only (repro/gate.json: r8 passed, base failed; base qwen3b
   directive identical on 35 of 36 tasks, the design requires 36 of 36). The r8 part reproduced exactly.
   The frozen runner and report apply the fail action per part: the base cells were rerun in this tree and
   used; K's r8 cells stayed shared. DESIGN.md's sentence can also be read as rerunning the 7 r8
   trainings after any gate failure. Under that reading the r8 cells should have been rerun; they were not.
   Because the r8 part reproduced bit-for-bit (order, loss trace, edit norm, 36 of 36 outputs), we expect
   no change, but this is stated as a deviation from the literal text.
2. Budget cut (expected in DESIGN.md): the neighbour row (qwen3b 3e-4) is partial. r4 and r32 have seed
   700 only; s701 of r4 and r32 was not trained. R1's rate step therefore rests on the cells present, and
   R5(b) (Spearman over qwen3b's 8 cells) is "not resolved" because sidecar means are missing for two
   cells, as the design's rule says.
3. Verdicts: R2, R3, R4, R5 not resolved (combined). Per contrast: R2 qwen3b r4 held, r16 and r32 not
   resolved; R3 qwen3b r4 held, others not resolved; R4 sc2_3b r16 held, others not resolved.

Added after the verifier pass (2026-11-05 11:08):
4. R1's rate step: the 3e-4 side has seed 700 only for every rank in the mean (r4 and r32 have no seed 701,
   so the per-seed mean over ranks exists for 700 only); the 1e-4 side has seeds 700 and 701. report.json's
   "seeds": [700, 701] records the plan, not the cells used.
5. The qwen3b r8 1e-4 seed-702 cell was trained in this study (log 09:26:32); the other r8 cells are K's.
   The gate reran seed 700 of each model's r8 cell only.
6. The log's START line records "harness has uncommitted changes" at 01:11. The working tree then cannot
   be reconstructed; the only committed harness change since the tag is gap_classeval_altx.py (new file,
   not imported by gap_rank*), and gap_rank*.py at HEAD equal the tag.
7. Consequence of item 1 stated in the paper: the fail action also required K's r8 values to be reported
   beside, not in, the contrasts; every R3/R4 contrast (including the held ones) and the scale-arm
   contrast with r8 use them; R2 compares each predicted rank (r4, r16, r32) with the rerun base cells; the reported, unpredicted
   r8 rows against base use the stored r8 cells.
   On item 6: the dirty check (factors_run.py, git status --porcelain -- harness) also counts untracked
   files. gap_classeval_altx.py was created at 08:09:54 (after the run start), so it does not explain
   the flag. Two untracked files in harness/ existed before the run: mailer_log.txt (created
   2026-10-31) and temperature_log.txt (created 2026-11-02); either would set it. Not proven.

Completion addendum (ADDENDUM_completion.md, tag rank-completion-v1, commit 83ca992), run 2026-11-05:
8. (A) Budget cut closed. `gap_rank --run --cells-from ../runs_gap/rank/completion_cells_A.json --max-hours 1.5`,
   log logs/gap_rank_20261105-125232.log, END exit=0 (6 done: qwen3b 3e-4 s701 r4 and r32 trainings and
   their 4 T cells). Every planned cell now has all its planned seeds; items 2 and 4 no longer apply to the
   completion report (R1's rate step uses seeds 700 and 701 on both sides; R5(b) is evaluated).
9. (B) Fail action applied in full. `gap_rank --run --rerun-r8 --max-hours 1.5`, log
   logs/gap_rank_20261105-131106.log, END exit=0 (21 done: the 7 r8 trainings K held and their 14 T cells,
   in this study's trees under K's keys). report_completion.json/.md use the rerun r8 cells in every
   contrast and put K's r8 values beside them. Every rerun equals K's stored training and cells exactly:
   order_head identical, loss_trace max relative difference 0, same final edit norm, 36/36 per-task
   neutral pass and directive joint (report_completion.json, completion.k_r8_beside). Item 1 is closed.
10. Which verdicts changed, and why. Against report.json: R5 combined "not resolved" -> "held" (R5(b)
   Spearman(edit norm, T neutral pass) over qwen3b's 8 cells -0.659, task-bootstrap 95% [-0.922, -0.310],
   rule: point <= -0.6; R5(a) manipulation check passed). No other combined or per-contrast verdict changed.
   The change comes from (A), not from (B): report_completion_kr8.json is the frozen default reading (K's
   r8 cells) of the completed tree (`gap_rank_report --out ../runs_gap/rank/report_completion_kr8.json`), and
   `gap_rank_completion.compare(kr8, completion)` finds no contrast value or verdict that differs between
   K's and the rerun r8 cells. Exploratory values that moved with (A): the neighbour contrasts and R1's rate
   step (report_completion.md).
11. The START lines of both completion logs say "harness has uncommitted changes". At the chain launch
   (12:52:29) `git status --porcelain -- harness` listed only the two untracked non-code files of item 6
   (recorded in completion_stdout.txt). No status was recorded at (B)'s start (13:11:06); that only those two
   files were then present is inferred (no harness commit after 13:00:21; the status after the run lists only
   them), not recorded.
12. Run (A) started at the tag's commit 83ca992. During run (A) (12:52:32-13:11:03) another session wrote
   gap_classeval_full.py (12:54-12:56), modified gap_classeval_confirm.py (12:54:47), wrote
   tests/test_gap_classeval_full.py (12:55:14) and committed them as 0cae3af (13:00:21); run (B) started at
   0cae3af. `git diff rank-completion-v1 0cae3af -- harness` touches only those three files, and no gap_rank*,
   factors_*, fx_* or gate code-path module imports gap_classeval* (grep), so both runs executed the tagged
   rank code. (The G1 kfull job waited behind runs (A) and (B) for the GPU lock from 13:00:47; G1 had not set
   RUN_PENDING, so the lock order followed the protocol.)
13. Reproducing report.json. The default reading now reads K's r8 cells first (ADDENDUM), but report.json
   itself is reproduced only on the tree without the six (A) files: with them present the default reading is
   report_completion_kr8.json (R5 held, neighbour cells complete). Checked by the verifier on a scratch copy
   without the (A) files: equal to report.json except the new_tree path; report.md identical.
14. report_completion.md prints a verdict for every R2 row, including rows that carry no verdict in DESIGN.md
   (sc2_3b's R2 rows, the r8 "known" rows, the r32a32 scale arm); their roles are in report_completion.json
   (R2.per_model.*.by_arm.*.role). Only qwen3b r4, r16, r32 against base are R2 verdicts.
