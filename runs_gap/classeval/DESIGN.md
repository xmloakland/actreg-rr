# G1: do the K and C results hold on independent tasks? ClassEval confirmatory design

Status: FROZEN 2026-11-05 before any generation on the held-out split, after the methodology
review (M1-M4, S1-S6 applied). Freeze = commit + tag `classeval-confirm-design-v1`; the runner
refuses the held-out split until that tag exists and the frozen files (this file and
`harness/actreg2/gap_classeval_{plan,stats,sens,confirm,report}.py`) are unchanged since it. Plan: `<root>\actreg3\.claude\work\2026-11-04-gap-closing\round2\PLAN.md`, item G1.

## Why

Both papers repeat their results over training seeds on one task set (exec_bench_v3: 30 V, 36 T
tasks). Neither shows that the result holds on tasks it was not developed on. The ClassEval-derived
Extract Class bench (`bench_classeval/BUILD.md`, 41 HELD-OUT tasks, 19 natural and 22 merged,
built from ClassEval, Du et al. 2023) is independent of both: different authors, larger classes
(median 280 / 508 tokens against v3's 134), suites that test fields and constructor signatures.
Nothing, base or adapted, has been generated on the held-out split.

This study scores STORED adapters only. No training. It cannot change any number in either paper;
it adds a task-level replication, reported whatever it shows.

## Scope (trimmed to the GPU budget)

The parent set a budget of about 4 GPU-hours on the RTX 3090 for this study (the night's queue is
10 GPU-hours shared by three studies). The full replication (every criterion's pick, both prompts,
all four models: 296 cells) would take roughly 35 GPU-hours at the measured speed, so the scope is
cut, in this order, prompts before models; no seed is cut:

1. **Prompts.** Every adapter is scored under the NEUTRAL prompt only, the outcome of both
   headlines. The directive prompt is dropped, with Paper K's joint-win tie (K-G4). On the smoke
   tasks the directive joint-win was 0/8 in all 9 directive cells of the dry run, and directive
   pass 0/8 on both Qwen models (base and adapter); it was NOT at the floor on StarCoder2 (2/8) or
   Granite (base 5/8, adapter 7/8). So the cut is the budget's, not the floor's, and the directive
   outcomes are untested here.
2. **Paper K: the picks the headline needs, on Qwen-3B.** The headline compares the lowest learning
   rate safe on V (`R-lowlr-safe`) with the pre-specified joint-win objective (`R-proposed`) over
   the 16 out-of-sample groups. In 10 of the 16 groups the two criteria pick the same setting, i.e.
   the same three stored adapters; under greedy decoding with the same batches their outputs are
   identical, so their paired difference is exactly 0 and needs no scoring. They differ in 6
   groups: 3 on Qwen-3B, 2 on StarCoder2, 1 on Qwen-7B. Scoring all 6 (36 adapters) measures at
   about 5 GPU-hours on its own, so K is cut to **Qwen2.5-Coder-3B**, the primary model of both
   papers: its 4 groups (3 differ), 6 settings x 3 selection-stage seeds (400-402) = **18
   adapters**. The estimand is the mean over Qwen-3B's 4 groups, not over all 16. Cut: the
   StarCoder2 and Qwen-7B groups, and the other criteria's picks (usefulness, lowest loss, safety
   only, rewrite, unconstrained lowest lr: K-G2).

   **v3 counterpart of this estimand** (rule_compare.json `confirm_oos.outcomes.same_source`, the
   same stored adapters, seeds 400-402, on the 36 v3 T tasks; recomputed from the per-task cells in
   `runs_s1b/qwen3b/cells` by `gap_classeval_sens.v3_k_arrays`, identical): lowest safe lr minus
   joint-win objective = edit plain 0.787 - 0.704 = **+0.083**; edit + ActReg 0.935 - 0.898 =
   **+0.037**; LoRA + ActReg 0.852 - 0.528 = **+0.324**; LoRA plain 0 (same pick). Mean over the 4
   groups **+0.111** (the reviewer's +0.118 was not reproduced; +0.111 is the value of the files).
   Most of it is the LoRA + ActReg group, where the objective picked lr 3e-4. Seed matching: on
   v3 the paper's headline (+0.035 over 16 groups) is also same-source (both picks from seeds
   400-402), but the paper's first, mixed pass took the objective's outcomes from the 20 new test
   seeds (500-519) of the confirmatory tree, i.e. not seed-matched; here both arms are always the
   seed-400-402 adapters, paired by seed (see Analysis).

   **The result sentence is fixed now:** "In Qwen-3B's four groups, the settings each rule picked
   on v3 V, scored on 41 ClassEval tasks, give a lowest-safe-lr minus joint-win difference in
   neutral pass of X [lo, hi] (v3: +0.111); K-G1 <verdict>." It is never written as "the 16-group
   headline replicates".
3. **Paper C: one model, all seeds.** The corpus-order contrast (original order vs public-first,
   paired by seed) on **Qwen2.5-Coder-3B**, all 6 seed pairs (600-605) = **12 adapters**. The
   other three models are cut.
4. **Base model.** Qwen-3B, neutral prompt: 1 cell, the reference for safety and collapse.

Trimmed total: **31 cells** (one cell = one adapter or base model, one prompt, all 41 tasks), 1,271
generations, all on Qwen-3B, estimated **3.9 GPU-hours** (measured lower bound; see "Dry run and
GPU time"). The full plan stays in the code (`--scope full`) for a later slot; the runner refuses
it on the held-out split under this tag.

### Adapters (read only, sha256 checked against each sidecar, trained under frozen design 35cadee5e60feea6)

Paper K, `<root>\actreg_rr_locus\runs_confirm\<model>\adapters\<stem>__s{400,401,402}.pt`; picks
from `harness/analysis/rule_compare.json` (`confirm_oos`, sha256 b2e016c0..., commit 41f9a3f):

| group | lowest safe lr (R-lowlr-safe) | joint-win objective (R-proposed) | here |
|---|---|---|---|
| Qwen-3B edit plain | F1@L25 task lr 1e-4 | F1@L25 task lr 3e-4 | scored |
| Qwen-3B edit + ActReg | F1@L25 probe lam 3 lr 1e-4 | F1@L25 probe lam 10 lr 1e-4 | scored |
| Qwen-3B LoRA + ActReg | F2@all probe lam 1 lr 1e-4 | F2@all probe lam 1 lr 3e-4 | scored |
| Qwen-3B LoRA plain | F2@all task lr 1e-4 | the same pick | d = 0, not scored |
| StarCoder2 edit + ActReg | F1@L25 probe lam 1 lr 1e-4 | F1@L25 probe lam 10 lr 3e-4 | cut |
| StarCoder2 LoRA + ActReg | F2@all probe lam 10 lr 1e-4 | F2@all probe lam 10 lr 3e-4 | cut |
| Qwen-7B LoRA + ActReg | F2@all probe lam 3 lr 1e-4 | F2@all probe lam 10 lr 1e-4 | cut |

The differing rows are the paper's 6 "groups where the lowest safe lr and the proposed rule differ";
`gap_classeval_plan.k_differing` derives them from rule_compare.json.

Paper C, `<root>\actreg3\runs\corpus_test\qwen3b\adapters\ct__qwen3b__{orig,facade}__F1@L25__task__lr0.001__s{600..605}.pt`
(the corpus test's plain one-layer edit at lr 1e-3, 200 steps; keys from `actreg3.corpus_test.key_of`, imported).

Every adapter loads with the harness's own loaders (`nextexp.load_iv` for the replication's
adapters, `families.load` for the corpus test's); no actreg3 training code is needed.

## Generation and scoring (as the harness does)

* Models at the frozen revisions of `harness/frozen/design.json`, fp16, the frozen decoding
  snapshot (checkpoint generation config, greedy forced; `assert_decoding_pinned` before every
  batch). Prompts: the frozen exec_bench_v3 neutral template (`bench.load_prompts`).
* Budget: **1024 new tokens** (BUILD.md: sources up to 640 tokens; v3 uses 448). Prompts must fit
  the harness limit of 1024 tokens; a task whose prompt is longer, or whose prompt + 1024 exceeds
  the model's context, is excluded for that model in every arm (paired), and listed. (Not expected:
  the largest source is 640 Qwen tokens.)
* **Batch size: the harness's, 12 for Qwen-3B** (`config.MODELS`; `GEN_BS` is empty), tasks in
  manifest order, so the 41 tasks run as batches of 12, 12, 12, 5, identical for every arm; the
  "same pick, same output" argument of the Scope relies on this. A larger batch might be faster but
  was not timed cleanly before the freeze (see the probe below) and is not used.
* Scoring: `scoring.score_generation` unchanged (frozen extractor `codeutil.extract_code`, test pass
  in the sandbox, LCOM4, joint). The stray-fence extraction quirk (BUILD smoke point 2) is part of
  the frozen rule; records keep the raw text, so the K-A audit's correction, if any, can be applied
  afterwards as a labelled sensitivity analysis (CPU), never as the primary outcome.
* Generation uses `gap_classeval_confirm.generate_with_ids`, the harness's `generate_batch` step
  for step (tested to give identical text) that also keeps the generated token ids of every task,
  so the budget sensitivity can cut them later without regenerating.
* Records (raw text, generated token ids, extracted code, every score field) are ClassEval-derived (NC licence) and go to
  `<root>\actreg_gap\classeval\heldout\<model>\<arm>__neutral.json`; the repository keeps the log
  (`runs_gap/classeval/heldout/run.log`: command, commit, environment, one line per cell, END exit
  code), the ledger of cell means (`ledger.jsonl`) and the report (`report.json`, `report.md`).

## Outcomes

* **Neutral pass** (primary for both papers): share of tasks whose rewrite passes the task's suite.
* Unsafe (Paper K): a setting's mean neutral pass below its base model's ClassEval neutral pass
  minus 0.05 (the paper's margin, on point estimates).
* Collapsed (Paper C): an adapter's neutral pass below 0.30 (the collapse map's threshold).
* Entry-class NameError share (Paper C): among an adapter's failed tasks, the share whose error is a
  NameError naming the task's public class (`actreg3.failures.classify` / `missing_name`, imported).
* **Code truncated** (per task, per arm): the generation reached the 1024-token budget AND its
  extracted code does not parse. Reported per arm for K and C, because an arm that writes longer
  code could lose tasks to the budget rather than to broken behaviour (a truncation confound,
  strongest for C, where the public-first order changes what is written first).
* Descriptive only: parse rate, budget hits, stray-fence quirk count; the K-G1 and C-G1 differences
  separately on natural and on merged tasks (point estimates, with the same bootstrap, no verdict);
  and the size-matched subset (9 held-out natural tasks of at most 261 tokens), which is descriptive
  and is NOT the budget sensitivity (that is the 448-token cut below).

## Analysis

The unit of replication is the TASK; the papers resampled seeds (and, for K, groups). So the
primary interval is a **hierarchical bootstrap** (`gap_classeval_stats`, B = 10,000, seed
20261104, percentile 95%): each draw resamples the 41 tasks with replacement (one draw shared by
every arm, so task difficulty stays paired) and the training seeds. **Verdicts come only from
this hierarchical interval; the papers' own machinery (sign-flip, groups-resampled bootstrap,
Hodges-Lehmann) is reported beside it and never changes a verdict.** Groups are fixed strata.

Seeds are paired: in the harness trainer a run's seed fixes the data order (`np.random.seed(seed)`
before the per-epoch shuffle of the same 90 examples) and the initialisation (`torch.manual_seed`),
which is the same for two settings of the same family. So the two settings of a K group with the
same seed share data order and initial weights, and the corpus test's orig and facade runs of a
seed share both by design. In each bootstrap draw one seed resample is shared by the two arms of
a K group (and by the orig/facade pair in C).

* **Paper K (K-G1).** Per Qwen-3B group g: d_g = mean neutral pass of the lowest-safe-lr pick minus
  that of the joint-win objective's pick (mean over the 3 seeds of the mean over tasks); d_g = 0
  exactly for LoRA plain (same pick). Statistic: mean of d_g over Qwen-3B's 4 groups. (The paper's
  statistic is over all 16 groups: +0.035 [0.003, 0.079] on v3 T; this study does not re-estimate
  it.) Interval: hierarchical with the 4 groups FIXED (tasks and paired seeds resampled), primary.
  Comparison lines only: the same draws with the groups also resampled, and the paper's bootstrap
  over groups only (B = 2,000, seed 0); both are coarse with 4 groups.
* **Paper C (C-G1).** Per seed pair j: d_j = facade minus orig neutral pass over the tasks. Statistic:
  mean of d_j over the 6 pairs (one model, so the paper's equal-weight pooling over models is the
  plain mean; the paper's Qwen-3B row on v3 T was +0.542, its pooled value +0.514).
  Intervals: hierarchical (tasks x seed pairs) primary; the paper's machinery
  (`actreg3.intervene_stats.pooled_test`: exact sign-flip over the 6 pairs, two-sided, and the
  cluster bootstrap over pairs) and the per-model Hodges-Lehmann interval with exact Wilcoxon p
  (`intervene_stats.paired`) beside it. With 6 pairs the smallest attainable two-sided sign-flip p
  is 2/64 = 0.031.
* Multiplicity: one primary prediction per paper (K-G1, C-G1); the others are secondary, each
  reported on its own rule, no correction. No prediction is dropped or added after the run.

## Predictions (written before any held-out generation)

Each is reported **held**, **not held** or **not resolved** by the rule given; "incomplete" if a
cell it needs is missing (never imputed).

* **K-G1 (primary, K headline, superiority).** On ClassEval, over Qwen-3B's 4 groups, the
  lowest-safe-lr pick passes more tasks under the neutral prompt than the joint-win objective's
  pick. Held: hierarchical lower bound of (lowest safe - joint-win) > 0. Not held: upper bound < 0.
  Not resolved: otherwise. Reported with it: the 3 non-zero per-group differences and in how many
  the lowest safe lr is better / worse.
* **K-G1-NI (secondary, non-inferiority).** The lowest-safe-lr pick is not worse by more than 0.05:
  held when the lower bound > -0.05, not held when the estimate <= -0.05, else not resolved.
  **Held here does not mean the result replicated**; it is reported only beside K-G1.
* **K-G3 (secondary, "the regularized edit is safe").** The joint-win objective's one-edit + ActReg
  pick on Qwen-3B (lam 10, lr 1e-4) is safe on ClassEval: mean neutral pass >= base - 0.05 (point
  estimate, the paper's rule). Held: safe. Not held: unsafe. Interval: arm minus base, tasks x
  seeds. (The paper's claim covers four models; the other three are out of scope and not claimed.)
* **C-G1 (primary, C headline).** Public-first adapters pass more tasks than original-order adapters
  on ClassEval. Held: hierarchical lower bound > 0 and sign-flip two-sided p < 0.05. Not held: the
  estimate <= 0. Not resolved: otherwise, and also when both arms' mean pass is below 0.10 (floor).
  With 6 pairs, "held" needs all 6 pairs positive: one pair <= 0 gives a two-sided sign-flip
  p >= 0.0625, so C-G1 is then "not resolved" at best, whatever the interval.
* **C-G2 (secondary, the collapse is removed).** If Qwen-3B's base neutral pass on ClassEval exceeds
  0.30 (the flag is defined) and at least one original-order adapter collapses (pass < 0.30), fewer
  public-first adapters collapse than original-order ones. Held / not held by that count; not
  resolved when no original-order adapter collapses or the flag is undefined.
* **C-G3 (secondary, the public class stops going missing).** The entry-class NameError share falls
  (facade minus orig, mean over pairs < 0). Held: the paper's cluster-bootstrap upper bound < 0. Not
  held: the estimate >= 0. Not resolved: otherwise, or when the original-order adapters have fewer
  than 5 entry-class NameErrors in all (nothing to remove). Reported split (descriptive): per arm,
  the share of failures that are code-truncated, and the entry-class NameError share among the
  complete (not truncated) failures, so a fall caused by truncation is visible.

## Sensitivity (pre-registered, CPU, after the run; never changes a verdict)

* **Budget, 448 tokens** (v3's budget): every held-out generation is cut at its first 448 stored
  token ids, decoded as the harness decodes, re-scored with `score_generation`, and the whole
  report is recomputed (`python -X utf8 -m actreg2.gap_classeval_sens --truncate 448`;
  `heldout/report_trunc448.json/md`). If C-G1 or K-G1 changes direction at 448, that is reported
  as a budget dependence of the result.
* Extraction (K-A): if the K-A audit fixes the stray-fence quirk, the corrected extractor is
  applied to the stored texts as a second labelled sensitivity.

## Contamination check (done before the freeze)

The names of all 75 ClassEval classes used in the 49 derived tasks, and the 49 task entry names
(merged names included), were searched as whole words in the training data of every scored adapter:
`harness/assets/train_corpus_bp.json` (all K stems are `syn`; also the corpus test's ORIG),
`harness/assets/dev_corpus_bp.json` and `<root>\actreg3\runs\corpus_test\facade_first.json`.
**0 hits in each.**

## Operating characteristics (simulated before the freeze, CPU)

`python -X utf8 -m actreg2.gap_classeval_sens --simulate` (`runs_gap/classeval/simulation.json`;
400 replicates, seed 20261105), under the frozen statistics and verdict rules. Data: the v3 per-task
neutral records of the very adapters in scope (K: `runs_s1b/qwen3b/cells`, seeds 400-402; C:
`<root>\actreg3\runs\corpus_test\qwen3b\cells`, seeds 600-605; 36 v3 T tasks). Each replicate draws
41 tasks with replacement from the 36 (one draw for every arm). "v3 effect" uses the records as
they are (K +0.111 over 4 groups; C +0.542); "zero effect" swaps the two arms of each pair at
random per (seed, task), which keeps the pairing and has mean difference 0.

| prediction | scenario | held | not resolved | not held |
|---|---|---|---|---|
| K-G1 (superiority) | v3 effect | 0.970 | 0.030 | 0.000 |
| K-G1 (superiority) | zero effect | 0.005 | 0.995 | 0.000 |
| K-G1-NI (secondary) | v3 effect | 1.000 | 0.000 | 0.000 |
| K-G1-NI (secondary) | zero effect | 0.483 | 0.518 | 0.000 |
| C-G1 | v3 effect | 0.768 | 0.233 | 0.000 |
| C-G1 | zero effect | 0.003 | 0.495 | 0.503 |

Reading: at the v3 effect K-G1 is held 97% of the time and almost never at zero effect (0.5%); the
non-inferiority line is held half the time at zero effect, which is why it is secondary. C-G1's
power at the v3 effect is 0.77, limited by the 6-of-6 requirement of the exact sign-flip test
(two of the six v3 Qwen-3B pairs had small differences). These assume ClassEval behaves like v3
T; they say nothing about the size of the effect on ClassEval.

Cut with the scope, not tested here: K-G1 on the StarCoder2 and Qwen-7B groups (so not over all
16 groups), K-G2 (criteria that ignore correctness pick high, unsafe rates), K-G4 (joint-win tie),
K-G3 and C on StarCoder2, Granite and Qwen-7B, C-G1b (positive on >= 3 of 4 models), and every
directive outcome. The report prints these as "out of scope".

## Floor (decided before the run)

On the smoke tasks the directive joint-win was 0/8 in all 9 directive cells of the dry run, and
directive pass 0/8 on both Qwen models (base Qwen-3B: public class missing in 4 of 8). Directive
outcomes are out of this run's scope (above). If a later run adds them, the rule fixed here is: a
directive contrast is "not resolved (floor)" when the base directive pass is below 0.10 on at
least 3 of 4 models, or the pooled directive pass of the compared adapter cells is below 0.10
(`gap_classeval_report.floor_state`); on the smoke split 2 of 4 base models were below 0.10, so
the rule would not have fired there. For the neutral prompt no floor is expected (base Qwen-3B 7/8
on smoke). If Qwen-3B's held-out base neutral pass is below 0.30, its safety and collapse readings
are flagged "weak" (as Paper C does for Qwen-7B) and C-G2 is not resolved by its own rule. C-G1 is
"not resolved (floor)" if both arms' mean pass is below 0.10.

## How the results will be reported

As a task-level replication on an independent set, in each paper's limitations / threats as
appropriate, whatever the verdicts; a not-held K-G1 or C-G1 is reported as such. Paper 1 is not
re-read or re-framed by this study. Numbers enter the manuscripts only through the ledgers
(NUMBERS_K / NUMBERS_C) from `report.json`.

## Dry run (smoke split, 2026-11-04) and GPU time

Command: `python -X utf8 -m actreg2.gap_classeval_confirm --split smoke --subset timing` (HEAD
48264ac, the G1 files uncommitted), log `runs_gap/classeval/dryrun_smoke/run.log` (23:33 to 00:33,
END exit_code=0), ledger `dryrun_smoke/ledger.jsonl`, records `<root>\actreg_gap\classeval\smoke\`.
24 cells on the 8 SMOKE tasks: per model the base model under both prompts, one tier-A one-edit
adapter under both prompts, one LoRA adapter and one corpus-test original-order adapter under the
neutral prompt (seed 400 / 600). (BUILD.md reserves the smoke split for base models in
`classeval_smoke.py`; the brief asked for adapters here, for pipeline checks only. These values are
not findings and are never pooled with the held-out split.)

Pipeline checks passed: hash-checked split load; every adapter verified against its sidecar sha256
and the frozen design (nextexp LoRA and multi-edit loaders, families one-edit loader); the decoding
guard; the base Qwen-3B cells reproduce the earlier smoke exactly (neutral 7/8 pass, 7/8 parse;
directive 0/8 pass, 6/8 parse); scoring in threads beside generation; records on E:, aggregates
only in the repo; `gap_classeval_report --split smoke` runs and prints every prediction
"incomplete" (one seed per arm), as it must.

Seconds per batch of 8 tasks at 1024 new tokens (Qwen-3B batch size 12, so one batch per cell):

| model | base | one-edit (K) | LoRA (K) | corpus-test edit (C) | clean? |
|---|---|---|---|---|---|
| Qwen-3B | 98.2 / 98.3 | 101.1 / 106.5 | 174.3 | 85.6 | yes (23:36-23:48) |
| StarCoder2 | 56.2 / 54.1 | 56.2 / 89.0 | 164.8 | 90.8 | possibly shared GPU |
| Granite | 76.1 / 327.8 | 59.2 / 361.0 | 406.3 | 333.1 | no: shared GPU |
| Qwen-7B (bs 6: two batches) | 34.3+21.1 / 45.2+25.1 | 35.3+19.5 / 57.3+25.1 | 105.2+105.4 | 44.4+51.9 | after the other process ended |

The parent reported that another process (PID 45392, an audit regeneration) may have used the GPU
from about 23:50 without the lock; it had ended by 00:05. Only the Qwen-3B cells (all before 23:50)
are used for the estimate; the Granite numbers are clearly inflated. Most generations run to the
budget (the model keeps writing after the code), so a batch costs about the full 1024 decoding
steps whenever one task in it runs on.

**GPU-hour estimate of the trimmed scope** (`--estimate-from dryrun_smoke/ledger.jsonl`): per cell
4 batches (12, 12, 12, 5) x the measured seconds per batch, plus model load:

* lower bound (a batch of 12 costs what the measured batch of 8 did): base 0.11 h, Paper C 1.30 h,
  Paper K 2.47 h (12 one-edit cells at ~98 s per batch, 6 LoRA cells at 174 s), **total 3.93 h**;
* upper bound (time linear in batch size, 12/8): 5.87 h. Decoding at these batch sizes is
  memory-bound, so the time is expected near the lower bound; planning figure about 4 to 4.5 h.

A timing probe at batch 12 and 41 on Qwen-3B (base and LoRA, smoke prompts cycled, outputs
discarded, `--probe "qwen3b:12,41;qwen3b@F2:12,41"`) was queued behind the G2 run that holds the
GPU; its result goes to `dryrun_smoke/probe.jsonl` and changes nothing frozen here (the batch size
stays 12).

The frozen files changed after the dry run (token ids, truncation flag, statistics, verdicts). So
the six Qwen-3B dry-run cells are re-run with the TAGGED code on the smoke split before the
held-out run (`--split smoke --subset timing --models qwen3b --run-name smoke_tagged`, records `<root>\actreg_gap\classeval\smoke_tagged`, log
`runs_gap/classeval/smoke_tagged/run.log`), and their outcomes are compared with the untagged
dry run (same greedy outputs expected). Pipeline check only.

The full plan for reference: 296 cells, about 35 GPU-hours at these speeds (36 K-headline adapters
over all 6 differing groups alone: about 5 h).

## Run

```
cd <root>\actreg_rr\harness
python -X utf8 -m actreg2.gap_classeval_confirm --split smoke --subset timing --models qwen3b --run-name smoke_tagged
python -X utf8 -m actreg2.gap_classeval_confirm --split heldout --max-hours 5    # after the tag
python -X utf8 -m actreg2.gap_classeval_report --split heldout                  # CPU, after END exit_code=0
python -X utf8 -m actreg2.gap_classeval_sens --truncate 448                     # CPU, sensitivity
```

The two GPU commands run one after the other in one detached job (`runs_gap/classeval/run_chain.cmd`).

The runner takes the GPU lock (`mkdir <root>\gpu_lock`, owner.txt with PID and purpose, retry every
3 minutes), writes one line per finished cell, skips cells already stored on a restart, and releases
the lock at the end. Phase order: base (1), Paper C (2), Paper K (3). If the night's slot ends first,
`--max-hours H` stops cleanly between cells; the run resumes later on the same frozen scope, and no
prediction is read before every cell it needs is present. `runs_gap/classeval/RUN_PENDING` (holds
the rank study back) is removed when the run ends or is abandoned.
