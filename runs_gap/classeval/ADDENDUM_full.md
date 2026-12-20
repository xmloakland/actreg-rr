# G1 addendum: Paper K over all four models (scope `kfull`)

Status: FROZEN 2026-11-05 before any held-out generation of the cells it adds. Freeze = commit +
tag `classeval-full-design-v1`; the runner refuses `--scope kfull` on the held-out split unless that
tag exists and the files it freezes (DESIGN.md, this file, `harness/actreg2/gap_classeval_{plan,
stats,sens,confirm,report,altx,full}.py`) are unchanged since it (`gap_classeval_full.check_full_allowed`).
Parent design: `DESIGN.md` (tag `classeval-confirm-design-v1`). This addendum adds cells and
estimands; it changes no rule of the frozen design and no verdict of the frozen run.

## Why, and what is already known

The frozen run (DESIGN.md "Scope") was cut by budget to Qwen2.5-Coder-3B: its primary K prediction
covered Qwen-3B's 4 groups and came out **not resolved, +0.012 [-0.057, +0.083]** (heldout/report.md).
K-G3 covered Qwen-3B only: safe under the frozen extractor (+0.065), unsafe under the pre-registered
corrected extractor (-0.057; report_altx.md). DESIGN.md left the rest "for a later slot". This
addendum runs the Paper K part of that slot: K-G1 over all 6 groups where the two picks differ, and
K-G3 on all four models. Paper C's part stays as frozen (not extended here).

**This addendum is written after the Qwen-3B results were seen.** Three of the six differing groups
(and Qwen-3B's K-G3 cells) are therefore already observed; the new information is StarCoder2's two
groups, Qwen-7B's one group, and the K-G3 cells of Qwen-7B, Granite and StarCoder2. The estimands
include the observed Qwen-3B values as they are (no re-run, no exclusion); the conditional
simulation below states what that implies before any new cell is generated.

## Scope (27 new cells; 19 stored cells reused)

All under the neutral prompt, 41 held-out tasks, 1024 new tokens, the frozen decoding, the
harness batch size (`config.MODELS`: 12 for the 3B models, 6 for Qwen-7B), tasks in manifest
order, scoring `scoring.score_generation` unchanged. Adapters read only (sha256 against each
sidecar, frozen design 35cadee5e60feea6) from `<root>\actreg_rr_locus\runs_confirm\<model>\adapters\`;
picks from `harness/analysis/rule_compare.json` (sha256 b2e016c0..., checked).

| block | cells | what |
|---|---|---|
| stored (skipped on run) | 19 | Qwen-3B base + the 18 Qwen-3B K-G1 adapters of the frozen run, records already on E: |
| K-G1 new groups (first) | 18 | StarCoder2 edit + ActReg, StarCoder2 LoRA + ActReg, Qwen-7B LoRA + ActReg: both picks x seeds 400-402 |
| base | 3 | StarCoder2, Qwen-7B, Granite, neutral |
| K-G3 | 6 | the joint-win objective's one-edit + ActReg pick on Qwen-7B and Granite, seeds 400-402 (StarCoder2's pick is a K-G1 arm; Qwen-3B's is stored) |

| group | lowest safe lr (R-lowlr-safe) | joint-win objective (R-proposed) |
|---|---|---|
| StarCoder2 edit + ActReg | F1@L25 probe lam 1 lr 1e-4 | F1@L25 probe lam 10 lr 3e-4 |
| StarCoder2 LoRA + ActReg | F2@all probe lam 10 lr 1e-4 | F2@all probe lam 10 lr 3e-4 |
| Qwen-7B LoRA + ActReg | F2@all probe lam 3 lr 1e-4 | F2@all probe lam 10 lr 1e-4 |

| model | K-G3 pick (R-proposed, edit + ActReg) |
|---|---|
| Qwen-3B | F1@L25 probe lam 10 lr 1e-4 (stored) |
| StarCoder2 | F1@L25 probe lam 10 lr 3e-4 (also a K-G1 arm) |
| Qwen-7B | F1@L25 probe lam 10 lr 1e-4 |
| Granite | F1@L15 probe lam 3 lr 1e-4 |

Run order: the stored cells (skipped), then K-G1's new groups (StarCoder2, Qwen-7B), then per
model base and K-G3 pick (Qwen-7B, Granite, StarCoder2 base). Prompt lengths checked on CPU with
each frozen tokenizer: longest prompt 632 tokens (Qwen) and 756 (StarCoder2, Granite); Granite's
context is 2048, so 756 + 1024 fits; **no task is excluded on any model.**

GPU estimate (DESIGN.md timings; the frozen run's Qwen-3B one-edit cells took about 4.3 min, LoRA
cells about 8 min): StarCoder2 6 one-edit + 6 LoRA cells about 1.5 h, Qwen-7B 6 LoRA + 3 one-edit
cells (7 batches of 6) about 1.5-2 h, Granite 3 + bases about 0.5 h: **about 3.5-4.5 GPU-hours**.
(`estimate` on the dry-run ledger for the 27 new cells: lower 4.43 h, upper 8.47 h; the dry run's
Granite timings were inflated by a shared GPU, and the frozen run's Qwen-3B batches took about two
thirds of the dry-run time.)

## Estimands (fixed now)

d_g = mean neutral pass of the lowest-safe-lr pick minus that of the joint-win objective's pick in
group g (mean over seeds 400-402 of the mean over the 41 tasks); d_g = 0 exactly in the 10 groups
where the two picks are the same stored adapters (DESIGN.md "Scope", item 2).

* **(ii) primary: the mean of d_g over all 16 groups** (zeros included), the statistic of the
  paper's headline (+0.035 [0.003, 0.079] on v3 T, same-source).
* **(i) the mean over the 6 differing groups.** With the groups fixed and the same bootstrap draws,
  (ii) = (i) x 6/16 in every draw, so the superiority verdict of (i) and (ii) is the same by
  construction (tested: `test_estimand_ii_is_i_scaled_in_every_draw`). Both are printed.
* Per-model rows (Qwen-3B, StarCoder2, Qwen-7B; groups fixed): descriptive, no verdict.
* The frozen K-G1 (Qwen-3B's 4 groups) keeps its verdict; the report recomputes it from the same
  records as a consistency line only.

Interval: the frozen hierarchical bootstrap (`gap_classeval_stats.k_paired`, B = 10,000, seed
20261104): groups fixed, one task draw shared by every arm, one seed draw shared by the two arms
of a group (both picks in each new group are the same family: edit/edit or LoRA/LoRA, so a seed
fixes data order and initialisation for both). Comparison lines only: the same draws with groups
resampled, and the paper's groups-only bootstrap (B = 2,000, seed 0).

## v3 counterparts (computed before the run, same stored adapters, same code)

`python -X utf8 -m actreg2.gap_classeval_full --v3` -> `runs_gap/classeval/v3_counterparts_full.json`
(runs_s1b cells, seeds 400-402, 36 v3 T tasks).

| group | d on v3 T | d on ClassEval (already observed) |
|---|---|---|
| Qwen-3B edit plain | +0.083 | +0.073 |
| Qwen-3B edit + ActReg | +0.037 | -0.049 |
| Qwen-3B LoRA + ActReg | +0.324 | +0.024 |
| StarCoder2 edit + ActReg | -0.028 | to be run |
| StarCoder2 LoRA + ActReg | +0.046 | to be run |
| Qwen-7B LoRA + ActReg | +0.093 | to be run |

| estimand | v3 T, hierarchical [95%] | groups-only bootstrap (paper's method) |
|---|---|---|
| (ii) 16 groups | **+0.035 [+0.008, +0.064]** | +0.035 [+0.004, +0.083] (paper: [0.003, 0.079]) |
| (i) 6 groups | **+0.093 [+0.020, +0.170]** | +0.093 [+0.022, +0.191] |
| per model (mean over the model's 4 groups): Qwen-3B / StarCoder2 / Qwen-7B | +0.111 / +0.005 / +0.023 | |

The point value of (ii) reproduces the paper's +0.035 exactly; the groups-only interval differs
from the paper's in the third decimal (different draw order in rule_compare_oos), which changes no
reading.

K-G3 on v3 T (objective's edit + ActReg pick minus base, `base_T_pass` of rule_compare.json): Qwen-3B
0.898 - 0.611 = +0.287; StarCoder2 0.806 - 0.778 = +0.028; Granite 0.991 - 1.000 = -0.009; Qwen-7B
0.296 - 0.194 = +0.102. All four safe on v3.

## Predictions and rules (written before any new held-out cell)

Each is held / not held / not resolved by the frozen rules; "incomplete" if a cell it needs is
missing (never imputed).

* **K-G1 (primary, superiority), estimand (ii).** The lowest-safe-lr pick passes more ClassEval tasks
  than the joint-win objective's pick. Held: hierarchical lower bound > 0. Not held: upper bound < 0.
  Not resolved: otherwise. (i) is printed with its own verdict, identical by construction.
* **K-G1-NI (secondary, non-inferiority), decided on (i).** Held when (i)'s lower bound > -0.05; not
  held when (i)'s estimate <= -0.05; else not resolved. On (ii) it is printed as a labelled line only:
  the 10 structural zeros dilute it (it was held in 100% of the zero-effect simulations, so it says
  nothing). **Held does not mean the result replicated.**
* **K-G3 (secondary), all four models.** Per model: the objective's one-edit + ActReg pick is safe
  when its mean neutral pass >= that model's base neutral pass - 0.05 (point estimates, the paper's
  rule, as frozen). Held: safe on all four. Not held: unsafe on any. Interval per model: arm minus
  base, tasks x seeds (descriptive). A base below 0.30 is flagged "weak" (as DESIGN.md does). The
  Qwen-3B row is already known: safe under the frozen extractor, unsafe under the corrected one;
  so under the altx sensitivity K-G3 **cannot** be held, whatever the new models show.
* Multiplicity: one primary (K-G1 (ii)); the rest secondary, each on its own rule, no correction.
  Nothing is dropped or added after the run.

**Result sentence, fixed now:** "Over all 16 groups (d = 0 in the 10 where the picks agree), the
lowest-safe-lr minus joint-win difference in neutral pass on 41 ClassEval tasks is X [lo, hi]
(v3: +0.035); over the 6 differing groups Y [lo, hi] (v3: +0.093); K-G1 <verdict>." Never "the
headline replicates" unless K-G1 is held.

## Operating characteristics (CPU, before the run)

`python -X utf8 -m actreg2.gap_classeval_full --simulate` -> `simulation_full.json` (400
replicates, seed 20261106; v3 records of the 6 differing groups, 41 tasks drawn from the 36 per
replicate; zero effect = the two picks swapped at random per (seed, task)).

| prediction | scenario | held | not resolved | not held |
|---|---|---|---|---|
| K-G1 (ii) and (i) | v3 effect, all 6 groups | 0.840 | 0.160 | 0.000 |
| K-G1 (ii) and (i) | zero effect | 0.003 | 0.998 | 0.000 |
| K-G1-NI on (i) | v3 effect | 1.000 | 0.000 | 0.000 |
| K-G1-NI on (i) | zero effect | 0.538 | 0.463 | 0.000 |
| K-G1-NI on (ii) | zero effect | 1.000 | 0.000 | 0.000 |
| **K-G1 (ii), conditional** | Qwen-3B as observed on ClassEval, the 3 new groups at their v3 effect | **0.005** | 0.995 | 0.000 |
| K-G1 (ii), conditional | Qwen-3B as observed, new groups at zero effect | 0.000 | 1.000 | 0.000 |

Reading: unconditionally the extension would detect the v3 effect 84% of the time. Conditional on
what Qwen-3B already showed, even v3-sized effects in the three new groups give "held" 0.5% of the
time: **the expected verdict of K-G1 is "not resolved"**. The run is still worth doing: it gives the
four-model estimate and interval that Paper K's headline is about, the direction of the three
unseen groups, and K-G3 on all four models. The conditional scenario pairs ClassEval task j with
the j-th drawn v3 task in the bootstrap; it is an approximation.

## Sensitivities (labelled, CPU, after the run; never change a verdict)

* Extraction (K-A): the corrected extractor (`gap_classeval_altx.rescore_records`, unchanged) on all
  46 cells: `heldout/report_full_altx.json/md`.
* Budget, 448 tokens: every generation cut at its first 448 stored token ids and re-scored
  (`gap_classeval_sens.truncate_records`, unchanged): `heldout/report_full_trunc448.json/md`.
* Descriptive: per-arm pass, code-truncated share, budget-hit share; K-G1 on natural and merged
  tasks.

## What is unchanged

DESIGN.md's decoding, budget, batch sizes, task order, scoring, extractor (primary), statistics,
margins, verdict functions, record root (`<root>\actreg_gap\classeval\heldout\<model>\`, never in git),
read-only adapter checks and forbidden write trees. The frozen run's files (`heldout/run.log`,
`ledger.jsonl`, `report*.json/md`) are never rewritten: the extension writes `heldout/run_full.log`,
`heldout/ledger_full.jsonl`, `heldout/report_full*.json/md` (the report writer refuses to overwrite).
Paper C: nothing added.

## Run

```
cd <root>\actreg_rr\harness
python -X utf8 -m actreg2.gap_classeval_confirm --split heldout --scope kfull --detach     # GPU, after the tag
python -X utf8 -m actreg2.gap_classeval_full --report                                     # after END exit_code=0
python -X utf8 -m actreg2.gap_classeval_full --report --altx
python -X utf8 -m actreg2.gap_classeval_full --report --truncate 448
```

GPU lock `<root>\gpu_lock` (mkdir, owner.txt, retry every 3 min; another study's lock is waited for,
never broken). Log: command, commit, environment, one line per cell, END exit code; a restart skips
stored cells.

## Methodology self-check (before the tag)

| check | answer |
|---|---|
| Is anything chosen after seeing outcomes? | The decision to extend and the estimands are made after the Qwen-3B results (stated above). No new cell has been generated; the rules are DESIGN.md's, unchanged; Qwen-3B's values enter as observed. The conditional simulation states the expected verdict in advance. |
| Can (i) and (ii) disagree on superiority? | No (exact scaling with groups fixed; tested). They are not two chances at "held". |
| Is non-inferiority on (ii) meaningful? | No (held 100% at zero effect); it is decided on (i) and (ii) is labelled only. |
| Seed pairing valid in the new groups? | Yes: both picks of each new group are the same family (F1/F1 or F2/F2), so seed s fixes data order and initialisation for both. |
| Identical-pick zeros still exact? | Yes: no identical-pick group is scored; the zero argument (same adapters, greedy, same batches) is DESIGN.md's. |
| Task exclusions / context? | None on any model (checked with each frozen tokenizer; Granite 756 + 1024 < 2048). |
| Weak bases? | Qwen-7B's v3 base was 0.194; if a ClassEval base is below 0.30 its K-G3 row is flagged weak (reported, rule unchanged). |
| Budget confound? | Per-arm budget-hit and code-truncated shares reported; the 448 sensitivity is pre-registered. |
| Extractor? | Frozen extractor primary; corrected one as a labelled sensitivity, as in DESIGN.md. |
| Records and licence | ClassEval-derived records stay on E:; the repo gets logs, ledger, reports (aggregates, no task text). |
| Code size | gap_classeval_full.py and the changed runner are under 500 lines; tests in `tests/test_gap_classeval_full.py`. |
