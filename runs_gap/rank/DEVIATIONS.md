# G3 rank study: deviations and run record

Run: `python -m actreg2.gap_rank --run --max-hours 3`, tag rank-design-v1 (04f6bed); log
logs/gap_rank_20261105-011102.log. Started on the GPU 2026-11-05 08:01 after G1 released E:\gpu_lock.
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
