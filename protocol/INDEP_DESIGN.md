# Independent configuration and an insulated test of the selection rules (design, frozen before any run)

Date: 2026-11-20. Module: `harness/actreg2/indep.py` (runs), `harness/actreg2/indep_report.py` (analysis).
Output tree: `indep_runs/` (new; no earlier tree is read for outcomes or written).

## Why

Dr. Kim's documents of 2026-11-10/13 (`<root>\se_quality\feedback`) ask:

1. Revised proposal, sections 3 and 5: the three-edit approach is tried only when one edit has no safe
   setting (an approach-transition policy). "Alternatively, configure each approach independently before
   comparing approaches ... otherwise, additional experiments would be required."
2. Evaluation, section 2.3: the lowest-safe-learning-rate criterion "was developed through post hoc
   analysis. Its apparent advantage was not independently established in new training runs or an
   experimental setting insulated from the outcomes that informed the rule."
3. Evaluation, section 2.1: the unconstrained lowest rate gives almost the same result as the lowest safe
   rate.
4. Annotation p2: "Why 3? why not 4, 5, or any other numbers? It should be justified."

## Runs

- Models: qwen3b, sc2_3b, granite3b, qwen7b. Base model on all 66 tasks, both prompts (deterministic).
- Approaches, each configured on its own (no escalation): one edit at the probe layer, and three edits
  (layers of the replication: hidden indices qwen3b 16/21/26, sc2_3b 16/22/26, granite3b 6/11/16,
  qwen7b 14/20/26), each plain and regularized. 4 groups per model, 16 groups.
- Grid per group: plain lr {1e-4, 3e-4, 1e-3}; regularized lambda {1, 3, 10} x the same lr. 12 settings
  per edit count, 24 per model.
- Seeds 800, 801, 802 (never used before in this repository). Training otherwise as the replication
  (200 steps, Adam, batch 1, gate 0.19, 90 synthetic pairs).
- Phase 1: every setting x seed is trained and scored on the 30 validation tasks V, both prompts.
- Decision (CPU, written once to `<model>/selected.json`): the seven rules below are applied to each group
  from V outcomes and training losses only.
- Phase 2: every setting picked by at least one rule in a group is scored on the 36 test tasks T, both
  prompts, from the same three runs.
- Phase 3 (number of edits, descriptive): at the setting the pre-specified objective picks for each
  three-edit group, edits at 2 and 4 layers with the same spacing ending at the probe layer (hidden
  indices: qwen3b 21/26 and 11/16/21/26; sc2_3b 22/26 and 10/16/22/26; granite3b 11/16 and 1/6/11/16;
  qwen7b 20/26 and 8/14/20/26), seeds 800-802, scored on V and T; the one-edit setting at the same
  (lambda, lr) is scored on T as well, so that 1, 2, 3 and 4 edits are compared on the same seeds.

## Rules (definitions of `harness/analysis/rule_compare_rules.py`, unchanged)

R-proposed (pre-specified objective), R-rewrite, R-safety, R-usefulness, R-lowlr (unconstrained lowest
rate), R-lowlr-safe (lowest safe rate), R-loss (lowest final training loss). Safe: mean V neutral pass
>= base V neutral pass - 0.05. Unsafe on T: mean T neutral pass < base T neutral pass - 0.05.

## Hypotheses (fixed before any run)

- H1 (primary; item 2). Over the 16 groups, the picks of R-lowlr-safe pass more T tasks under the neutral
  prompt than the picks of R-proposed: paired percentile bootstrap over groups (2,000 draws, seed 0);
  supported if the 95% interval of the mean difference lies above zero.
- H2 (item 2). R-lowlr-safe leaves fewer groups unsafe on T than R-usefulness and fewer than R-loss.
  Supported if both counts are strictly lower.
- H3 (the check). In every group where no setting is safe on V, the fallback pick is also unsafe on T.
  Supported if this holds in all such groups (not evaluable if there is none).

## Descriptive (no hypothesis)

- R-lowlr minus R-lowlr-safe on T pass and T joint-win (item 3).
- Each approach configured on its own (item 1): which groups have a safe setting on V; the R-proposed
  picks of one and three edits compared on T (pass, joint-win), paired by seed.
- Number of edits 1-4 at the same setting (item 4).
- Collapse is reported with the relative line (a run is collapsed when its T neutral pass is below half
  of the base model's T neutral pass) and with the earlier 30% line.

## Not done, and why

- LoRA is not re-run: it was already configured on its own (no transition policy applies to it), and its
  grid would double the cost. The insulated rule test therefore covers the two edit approaches.
- The test stage of the replication (20 new seeds per pick) is not repeated: picks are scored from their
  own three runs, as in the paper's same-source comparison.

## Estimated cost

About 15 GPU-hours for phase 1, about 6 for phase 2, about 6 for phase 3 (RTX 3090).

## Amendment A1 (2026-11-19 23:40, before any candidate run; only the qwen3b base model had been scored)

The run must finish within one night (about 10 GPU-hours); the design above needs about 27. Changes:

- Groups: the three-edit approach only, plain and regularized, on all four models (8 groups). One edit is
  not re-run: it was already configured on its own, on the same grid and rule, in the replication.
  H1-H3 are evaluated over these 8 groups; with 8 groups H1 has little power, and this is reported.
- The number-of-edits sweep (phase 3) runs last, on seeds 800 and 801: 1, 2 and 4 edits at the
  setting the objective picks for each three-edit group, scored on V and T; 3 edits on the same two seeds
  come from phases 1-2. If the night ends first, the sweep is reported as incomplete for those models.
- Execution: two processes share the GPU for the 3B models (one holds <root>\gpu_lock, the other runs with
  --no-lock); Qwen-7B runs alone. Everything else (grid, seeds 800-802, rules, hypotheses, tests) is
  unchanged.

## Amendment A2 (2026-11-20 00:12; execution only, no outcome seen)

Two processes on the GPU filled its 24 GB and ran far slower than one (a training took 440 s instead of
about 25 s), so the second lane was stopped at 00:10 before it finished any job; its Granite base cells
were not written. Single lane from then on, in this order: qwen3b and sc2_3b core (running), qwen7b
core, the sweeps for qwen7b, qwen3b and sc2_3b, then granite3b core and sweep last. Whatever has not
finished when the night ends is reported as not run.

## Amendment A3 (2026-11-20 00:45; no decision or test outcome seen; 8 validation cells of qwen3b scored)

The machine is shared tonight (another project's browser tests take about 13 of 24 CPU cores), so every
job runs 1.5 to 3 times slower than in October. To finish what matters most within the night:
order qwen3b, qwen7b, sc2_3b, granite3b (core, then sweep, per model); the number-of-edits sweep is
restricted to the regularized three-edit group (the alignment term is the method under study). Models
or phases not reached are reported as not run, and H1-H3 are evaluated over the groups that finished.

## Status 2026-11-20 03:05: stopped by a GPU failure

At 03:01 a CUDA "unknown error" stopped the qwen3b validation stage, and the driver then reported
"GPU is lost. Reboot the system to recover this GPU". Stored at that point: the qwen3b base model and
63 of the 72 validation evaluations of its three-edit grid (seeds 800-802); no decision, no test
evaluation, no other model. Nothing has been read for a decision. After a reboot the study resumes
where it stopped (finished jobs are never repeated):

    <root>\actreg_rr\harness\run_indep.cmd    (order of amendment A3, each step retried up to 3 times)

Estimated remaining GPU time at the October rates: qwen3b and qwen7b about 5 hours, all four models
and the sweeps about 13 hours.

## Status 2026-11-21 08:33: finished

The GPU was back at 10:11 on 2026-11-20 (after a restart of the machine at 09:55) and the study resumed
where it stopped, in the order of amendment A3, with nothing repeated. All 8 steps (core and sweep for
each model) ended with exit 0. Two steps (granite3b core and granite3b sweep) were stopped by the operator
when the process filled the GPU's memory and stalled, and were restarted by the chain's retry; finished
jobs were kept, and only the unfinished job was redone. No decision file was written twice. The analysis
ran once, after the end line: `python -m actreg2.indep --report` -> indep_runs/report.json and report.md.
Groups complete: 8 of 8. H1 not supported, H2 supported, H3 supported.
