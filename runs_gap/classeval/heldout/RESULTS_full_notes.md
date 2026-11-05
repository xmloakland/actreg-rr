# G1 Paper K extension (kfull): result sentence and reading notes

Written after the run (END exit_code=0, `run_full.log`) and the independent review. Sources of
the values: `report_full.json`, `report_full_altx.json`, `report_full_trunc448.json`,
`ADDENDUM_full.md`, `../v3_counterparts_full.json` and `run_full.log` (per-cell pass counts); two
values come from checks outside the committed files and are labelled where they appear. The
reports themselves are not rewritten.

## Result sentence (as fixed in ADDENDUM_full.md)

"Over all 16 groups (d = 0 in the 10 where the picks agree), the lowest-safe-lr minus joint-win
difference in neutral pass on 41 ClassEval tasks is +0.023 [-0.001, +0.047] (v3: +0.035); over the
6 differing groups +0.061 [-0.003, +0.126] (v3: +0.093); K-G1 not resolved."

Not "the headline replicates". The lower bound of (ii) is -0.0010, right at zero: a borderline
"not resolved" under the strict rule lo > 0 (the reviewer's reruns with 40 other bootstrap seeds
gave lo between -0.0010 and 0.0000, never above 0; a review check, not a committed file).

## Verdicts

| prediction | frozen extractor | corrected extractor (altx) | 448-token cut |
|---|---|---|---|
| K-G1 (ii), primary | not resolved, +0.023 [-0.001, +0.047] | not resolved, +0.022 [-0.002, +0.048] | not resolved, +0.005 [-0.006, +0.016] |
| K-G1 (i) | not resolved, +0.061 [-0.003, +0.126] | not resolved, +0.060 [-0.005, +0.127] | not resolved, +0.012 [-0.016, +0.042] |
| K-G1-NI on (i) | held | held | held |
| K-G3, all four models | held (4 of 4) | not held (3 of 4; Qwen-3B -0.057) | held (4 of 4) |

## Reading notes

* **StarCoder2 runs to the budget.** Every StarCoder2 generation (base and all 12 adapter cells)
  reached the 1024-token budget (hit max 1.000). The largest group difference, StarCoder2 LoRA +
  ActReg +0.366 (objective's lr 3e-4 pick passes 4, 5, 5 of 41 per seed, `run_full.log`), falls to +0.154 at the
  448-token cut. The per-model StarCoder2 line +0.089 [+0.030, +0.148], the only interval in the
  report that excludes zero, is descriptive (no verdict) and budget-dependent; it should not be read
  as a model-level replication.
* **Per-group direction.** The lowest safe lr is better in 3 of the 6 differing groups and worse in
  3 (v3: 5 better, 1 worse; `v3_counterparts_full.json`). Without StarCoder2 LoRA + ActReg the remaining five differences are
  small and mixed (-0.049 to +0.073).
* **K-G3 on Qwen-7B is uninformative.** Qwen-7B's base passes 4 of 41 (0.098; flagged weak) and its
  K-G3 pick also passes 4 of 41 on every seed: +0.000 [-0.073, +0.073]. In 9 of the base's 37
  failures the task's entry class is not defined in the generation (ad-hoc check on the E: records,
  not the frozen classifier, which files all 37 as "other"). All 41 base outputs parse and are
  scored; reading the low base as model behaviour rather than a pipeline fault is an
  interpretation (v3 base was also low, 0.194). So "K-G3 held, 4 of 4" rests on three informative models, and
  under the corrected extractor it is not held because of Qwen-3B, as the addendum stated in advance.
* **Provenance.** The run started at the tag commit 0cae3af (log commit line, no dirty frozen
  files). The per-cell records carry a later HEAD (4394312 or 4748aa9) because other sessions
  committed paper and rank-study files to the repository during the run; `git diff 0cae3af c587595
  -- harness/` is empty, so the code that ran is the frozen code.
* **Freeze coverage (inherited from DESIGN.md).** The frozen file list does not include
  `scoring.py`, `config.py` or the imported `actreg3` helpers; none changed during the run.
* **Rounding.** The addendum's zero-effect row for K-G1 prints 0.003 / 0.998; the file
  (`simulation_full.json`) has 0.0025 / 0.9975.
