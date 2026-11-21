# REPRODUCE.md: from the paper's tables and figures to the scripts and files that produce them

This guide belongs to the replication package of the paper "What Evidence Does Configuring
Code-Model Fine-Tuning Need?". It records the file-level provenance that the
manuscript itself does not print: where every design, report, result file and table
generator lives in this repository, and the commits and tags that date each design.
Paths are relative to the repository root unless stated.

The repository is <https://github.com/xmloakland/actreg-rr>; an archival DOI will be given
in the final version. On acceptance, all adapters and per-generation records will be
deposited with the package in an archival open-science repository with a DOI.

## 1. Repository history note

The repository's history was rewritten on 17 October 2026 to correct the author identity.
Commit hashes recorded *inside* files written before that date refer to the pre-rewrite
history. In particular, the frozen design of the main study records the hash `07e9609`;
that hash names the commit that was current when the design was frozen, i.e. the parent of
the freeze commit, in the pre-rewrite history. In the current history the freeze commit is
`9d7439e`, tag `design-freeze-2026-09-30`.

## 2. What the package contains

- **Harness** (training, generation and scoring code): `harness/`.
- **Main study (pre-specified)**: the frozen design `harness/frozen/design.json`
  (commit `9d7439e`, tag `design-freeze-2026-09-30`; see the history note above), the
  pre-specified design text and the analysis `harness/actreg2/analysis.py`. Five
  hypotheses, four outcome-neutral checks, the sample size and the analysis were committed
  before data collection. Table S-hyp (`tab:hyp`) is computed by the main study's frozen
  analysis module and recorded in its results file.
- **Replication (pre-specified)**: module `harness/actreg2/confirm.py`; results in
  `runs_confirm/` (`CONFIRM_RESULTS.json`, produced by `python -m actreg2.confirm --report`).
  The selection files, result files, the run ledger and every per-task record are kept.
  In the replication's ledger `runs_confirm/ledger.jsonl` the line of kind `cf_selected`
  of each model is the time-stamped record of its selection and precedes that model's
  first test-stage training line. No code hash was recorded: the module entered version
  control after the runs, so "written before any run" rests on the ledger's order of
  selection and test lines.
- **Post hoc second round on Qwen-7B**: module `harness/actreg2/confirm2.py`; its design
  file `runs_confirm2/DESIGN2.json` was written on 13 October 2026, before its first
  training run; results, ledger and per-task records in `runs_confirm2/`.
- **Inherited material** (taken from the archive of the earlier study, with the commit and
  SHA-256 hash of each file recorded in the package): the 66-task benchmark with its
  validity self-check, the 90-pair training corpus and the generator that produced it, the
  24-pair development split, the frozen probe and scaler of each model, and the LCOM4
  implementation.
- **Analyses on the stored runs** (all read the stored per-task records and run ledgers and
  need only a CPU):
  - validation/test analysis: `harness/analysis/select_config.py`;
  - sensitivity and cost analyses of RQ1: `harness/analysis/rule_sensitivity.py` and
    `harness/analysis/cost.py`;
  - comparison of selection rules: `harness/analysis/rule_compare.py` (with helper modules
    `rule_compare_*.py`); its report `harness/analysis/rule_compare.md` lists the input
    trees, their hashes, the design and every per-group value. The rule-comparison curves
    are `rule_compare_curve_<model>.csv`. The input trees are the run trees of the main study and of the follow-up
    experiments, kept by the authors and not in the repository.
  - effectiveness analysis of RQ3: `harness/analysis/effectiveness.py`
    (`effectiveness.md` lists the source cell of every number), from the per-task records
    of `runs_confirm` and `runs_confirm2`.
- **Configuration studies of RQ1** in `runs_factors/`:
  - frozen designs `DESIGN.md` (dense grid S4 with route test `diag`, K1, K2; factor
    study S5 with full fine-tuning `fullft`, K3 to K8), `DESIGN_s6.md` (top-k study, S6-1
    to S6-5) and `DESIGN_s7.md` (single-layer study, S7-1 to S7-4); each design file states
    its hypotheses and their tests (there called "predictions") under the identifiers the
    paper uses;
  - tags: `factors-design-v1`, `s6-design-v2`, `s7-design-v1`. Each design was committed
    before its cells ran, with one exception: 11 of the 66 single-layer cells (LoRA at
    3e-4, seed 700; Qwen-3B layers 13, 25, 27, 32 and 35, StarCoder2 layers 6, 12, 13, 20,
    25 and 29) had already run in the factor and top-k studies before the single-layer
    design was tagged, and are shared with it by cell key (S7-4 rests on one of them, S7-2
    partly);
  - reports `k_report.md` and `.json`, `s6_report.md` and `.json`, `s6_third_seed.json`
    (which supersedes the two-seed S6-2 of `s6_report`), `s7_report.json`, written by
    `harness/actreg2/k_report.py`, `s6_report.py`, `s6_third.py` and `s7_report.py`;
  - layer rankings by `harness/actreg2/probe_rank.py` and `probe_boot.py`
    (`runs_factors/probe_rank/<model>.json` and `<model>_boot.json`);
  - runs by `harness/actreg2/factors*.py`; the two post hoc classifiers of the secondary
    outcomes by `harness/actreg2/fx_classify.py`;
  - per-task records `runs_factors/<model>/cells`, the third-seed rules
    `runs_factors/third_seed`, the run ledger and the logs; the adapter weights and the
    cached probe features are kept locally and can be regenerated by the same code;
  - the bodies of Tables S-factors-s4 to S-factors-s7 are written by
    `paper/manuscript/gen_round3_tables.py` from `runs_factors/k_report.json`,
    `s6_report.json` and `s7_report.json`.
- **ClassEval check** in `runs_gap/classeval/`:
  - first part: frozen design `DESIGN.md` (tag `classeval-confirm-design-v1`, commit
    `2080f0d`); reports `heldout/report.md` and `.json`, `heldout/report_trunc448.md` and
    `.json`, ledger `ledger.jsonl` of cell means, run log (results at commit `147e13c`);
  - four-model extension: addendum `ADDENDUM_full.md` (tag `classeval-full-design-v1`,
    commit `0cae3af`); reports `heldout/report_full.md`/`.json`,
    `heldout/report_full_altx.json` (corrected extractor),
    `heldout/report_full_trunc448.json` (448-token cut), `run_full.log` (END line
    `exit_code=0`; commit `c587595`) and `heldout/RESULTS_full_notes.md`;
  - scripts `harness/actreg2/gap_classeval_*.py`; tasks built by
    `harness/actreg2/classeval_build.py` from ClassEval at a pinned revision of its Hugging
    Face release (`bench_classeval/BUILD.md`). The package holds that script, the manifest
    (task ids, source ClassEval ids, metrics and SHA-256 hashes, no ClassEval code or
    tests) and the aggregate results. ClassEval's repository gives its code under MIT and
    its data under CC BY-NC 4.0, while its Hugging Face dataset card at the pinned revision
    declares MIT; we follow the stricter terms, so the derived tasks and the model outputs
    on them, which largely reproduce ClassEval code, are not redistributed and can be
    rebuilt with the script.
- **LoRA rank study** in `runs_gap/rank/`: frozen design `DESIGN.md` (tag `rank-design-v1`,
  commit `04f6bed`); completion addendum `ADDENDUM_completion.md` (tag
  `rank-completion-v1`, commits `83ca992` and `4748aa9`); `DEVIATIONS.md`; reproduction
  gate `repro/gate.json`; the logs, the ledger `ledger.jsonl` and the reports
  `report.json` (first run), `report_completion.json` and `.md`; scripts
  `harness/actreg2/gap_rank*.py`. The logs of both parts record uncommitted changes in the
  harness at their start; at the completion's launch these were two untracked log files,
  and the code the rank runs import was that of the tags.
- **Extractor audit**: `runs_gap/extract_audit/report.md`.
- **Test on new runs** in `indep_runs/`: frozen design `protocol/INDEP_DESIGN.md` (tags
  `indep-design-v1`, `indep-design-a1`, `indep-design-a2`, `indep-design-a3`); module
  `harness/actreg2/indep.py` (runs; `run_indep.cmd` resumes them) and
  `harness/actreg2/indep_report.py` (analysis); decisions `indep_runs/<model>/selected.json`, written
  once before any test evaluation; report `indep_runs/report.json` and `report.md`
  (`python -m actreg2.indep --report`, in `harness/`). Adapters (`*.pt`) are not committed.
- **Number sources**: `paper/manuscript/NUMBERS_K.md` lists the source of every number in
  the text of the paper, by section and revision round.

## 3. Tables and figures

Generated table bodies are in `paper/manuscript/sections/gen/`; the paper inputs them with
`\rawinput`. Hand-set tables take their values from the reports named here, and
`NUMBERS_K.md` gives the source of each value.

### Main paper

| Table | Label | Produced by | From |
|---|---|---|---|
| Models | `tab:models` | hand-set | inherited archive; base-model records |
| Transfer of the small edit | `tab:transfer` | hand-set | main study and follow-up results (`NUMBERS_K.md`, 04) |
| Out of sample | `tab:rules-oos` | `harness/analysis/rule_compare.py` (`gen/rule_compare_oos.tex`, mixed sources) and `harness/analysis/rule_compare_oos_table.py` (`gen/rule_compare_oos_same.tex`, same source) | `rule_compare.json`, `confirm_oos.outcomes(.same_source)`; the claims block is `confirm_oos.outcomes(.same_source).claims` |
| Configuration studies | `tab:factors` | hand-set | `runs_factors/` designs and reports (`NUMBERS_K.md`, Round 3) |
| Replication: selection | `tab:confirm-select` | `harness/analysis/fill_confirm.py` (`gen/confirm_select.tex`) | `runs_confirm/CONFIRM_RESULTS.json` |
| Replication: test | `tab:confirm-test` | `harness/analysis/fill_confirm.py` / `effectiveness.py` (`gen/confirm_test.tex`) | `runs_confirm/CONFIRM_RESULTS.json`, per-task records |
| New runs: three edits on their own | `tab:indep` | hand-set | `indep_runs/report.json` (`approaches`, `groups`); `NUMBERS_K.md`, Round 13 |
| New runs: number of edits | `tab:indep-k` | hand-set | `indep_runs/report.json` (`ksweep`); `NUMBERS_K.md`, Round 13 |

### Supplement

| Table / figure | Label | Produced by | From |
|---|---|---|---|
| Compute | `tab:compute` | `harness/analysis/cost.py` (`gen/cost.tex`) | run ledgers |
| Selection sensitivity | `tab:sens` | `harness/analysis/rule_sensitivity.py` (`gen/rule_sensitivity.tex`) | stored runs |
| Replication design | `tab:confirm` | hand-set | `harness/actreg2/confirm.py`, `runs_confirm/ledger.jsonl` |
| Replication secondary contrasts | `tab:confirm-secondary` | `fill_confirm.py` (`gen/confirm_secondary.tex`) | `CONFIRM_RESULTS.json` |
| Replication primary tests | `tab:confirm-primary` | `fill_confirm.py` (`gen/confirm_primary.tex`) | `CONFIRM_RESULTS.json` |
| Layer check | `tab:layer` | `fill_confirm.py` (`gen/confirm_layer.tex`) | `CONFIRM_RESULTS.json` |
| Added comparisons | `tab:added` | `fill_confirm.py` (`gen/confirm_supplement.tex`) | `CONFIRM_RESULTS.json` |
| Mechanism block | (`gen/confirm_mechanism.tex`) | `fill_confirm.py`, `effectiveness.py` | `CONFIRM_RESULTS.json` |
| Second round, tests | `tab:confirm2-tests` | `harness/analysis/fill_confirm2.py` (`gen/confirm2_contrasts.tex`) | `runs_confirm2/` |
| Second round, settings and outcomes | `tab:confirm2` | `fill_confirm2.py` / `effectiveness.py` (`gen/confirm2_test.tex`) | `runs_confirm2/` |
| Effectiveness | `tab:eff` | `harness/analysis/effectiveness.py` (`gen/effectiveness_main.tex`) | per-task records of `runs_confirm`, `runs_confirm2` |
| Effectiveness by difficulty | `tab:eff-diff` | `effectiveness.py` (`gen/effectiveness_difficulty.tex`) | same |
| Main-study hypotheses | `tab:hyp` | `harness/analysis/fill_hypotheses.py` (`gen/hypotheses.tex`) | main study's results file (frozen analysis `harness/actreg2/analysis.py`) |
| Rule comparison per model | `tab:rules-qwen3b`, `tab:rules-sc2`, `tab:rules-granite`, `tab:rules-qwen7b` | `rule_compare.py` (`gen/rule_compare_qwen3b.tex`, `_sc2_3b`, `_granite3b`, `_qwen7b`) | stored runs |
| Rule summary | `tab:rules` | `rule_compare.py` (`gen/rule_compare_summary.tex`) | stored runs |
| Lowest safe learning rate | `tab:rules-lowlr` | `rule_compare.py`, section "Lowest safe learning rate (K3)" (`gen/rule_compare_lowlr.tex`) | stored runs |
| Split sensitivity | `tab:rules-hardv` | `rule_compare.py`, section "Sensitivity to the validation/test split (K4c)" (`gen/rule_compare_hardv.tex`) | stored runs |
| Near-ties | `tab:rules-ties` | `rule_compare.py`, section "Ties (K6)" (`gen/rule_compare_ties.tex`) | stored runs |
| Pick agreement | `tab:rules-agree` | hand-set | `harness/analysis/rule_compare.md` |
| Exploratory test / selection on stored runs | `tab:test`, `tab:select` | hand-set | `harness/analysis/select_config.py` output |
| Grid on the stored runs | `tab:grid` | hand-set | stored runs (`NUMBERS_K.md`) |
| Learning-rate study details | `tab:factors-s4`, `tab:factors-diag` (the factor and layer tables `tab:factors-s5` to `s7` were removed from the paper on 2026-11-13; the script still writes them) | `paper/manuscript/gen_round3_tables.py` | `runs_factors/k_report.json`, `s6_report.json`, `s6_third_seed.json`, `s7_report.json`, `probe_rank/` |
| Extractor sensitivity | `tab:extract` | hand-set | `runs_gap/extract_audit/report.md` |
| ClassEval, first part | `tab:classeval` | hand-set | `runs_gap/classeval/heldout/report.json`, `report_trunc448.json`, `ledger.jsonl` |
| ClassEval, four models | `tab:classeval-full` | hand-set | `heldout/report_full.json`, `report_full_altx.json`, `report_full_trunc448.json` |
| Rate against strength (main) | `tab:lamlr` | hand-set from `harness/actreg2/lam_lr_sens.py` | `runs_gap/lamlr/lam_lr_sens.json` (reads `runs_confirm/CONFIRM_RESULTS.json`) |
| Replication outcomes figure | `fig:confirm-test` | `harness/analysis/fig_confirm.py` (`figs/fig_confirm_test.pdf`) | `CONFIRM_RESULTS.json` |
