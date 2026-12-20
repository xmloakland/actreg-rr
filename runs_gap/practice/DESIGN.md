# K-B design: practitioners' selection criteria as baselines (frozen before analysis)

Written 2026-11-04, before any pick of the new criteria below was computed. Already known when
this was written: the paper's own criterion comparison (`harness/analysis/rule_compare.py`,
`rule_compare.json`, Section 4 `tab:rules` and `tab:rules-oos`), including its lowest-final-
training-loss rule (R-loss) and its results. Nothing here changes the paper's rules or their
numbers; this adds rows computed with the same machinery.

## What is stored (checked 2026-11-04)

- Every adapter sidecar (`<tree>/<model>/adapters/<arm>.json`, `diag`) of the main, follow-up
  and confirmatory trees stores the TRAINING task loss only: `loss0`, `loss_final` (the last
  step's single-example loss, batch size 1), `loss_min`, and `loss_trace_every20` (the task loss
  at steps 0, 20, ..., 180). `actreg2/trainer.py` appends `l_task` (not `l_task + lambda * gate *
  l_align`) to the logged losses; so `loss_final` is the task loss alone, including for ActReg
  runs. (The R-loss definition in `rule_compare_rules.py` and the manuscript text, "including the
  alignment term where there is one", does not match the stored quantity; reported, not fixed
  here.)
- No validation loss is stored anywhere, and no intermediate checkpoint was kept or evaluated:
  every stored outcome is the last checkpoint (step 200) of its run.

Consequently two of the three practitioner criteria can be evaluated now on stored data and one
cannot; for the missing ones a GPU follow-up is designed below and NOT run.

## Criteria (new rows; the paper's rows are kept as references)

| id | criterion | reads | computable now |
|---|---|---|---|
| P-loss-late | lowest smoothed late training loss: per run the mean of the logged task losses at steps >= 100 (`loss_trace_every20[5:]`, steps 100-180, plus `loss_final`, step 199: six values), averaged over the candidate's runs; runs without a trace are left out (as R-loss); ties: one edit, then smaller lambda, then lower lr (R-loss's tie order) | training logs | yes |
| P-default | the default setting, last checkpoint, no search: learning rate 2e-4 (the common LoRA default, QLoRA, Dettmers et al. 2023) mapped to the candidate grid's nearest rate on a log scale (3e-4 in the {1e-4, 3e-4, 1e-3} grids; ties to the lower rate), lambda the smallest stored at that rate, one edit; no pick where that rate is not a candidate | nothing | yes |
| P-valloss | lowest validation loss: teacher-forced task loss of each stored adapter on the 24 development pairs (`harness/assets/dev_corpus_bp.json`, before -> after), mean over the candidate's runs | GPU forward passes | no (not stored) |
| P-earlystop | early stopping on validation loss: per run the checkpoint with the lowest dev loss, then that checkpoint's outcomes | GPU retraining with checkpoints | no |

References kept unchanged from the paper: R-proposed (the joint-win objective), R-lowlr-safe
(lowest safe lr), R-loss (lowest final training loss), R-inherited (development split), R-none
(random pick), the two oracles. "Last setting" in the practitioner sense (train once, ship the
final checkpoint) is how every stored outcome is defined; the selection question is which
setting, and P-default is the no-search answer.

## Units, outcome and statistics (as the paper's criterion comparison)

- Groups: (model, approach) groups of `select_config.GROUPS` over the four models; the
  in-sample block (stored main and follow-up trees, `rule_compare_data.load_raw`, V = first 30
  tasks, T = last 36) with its 10 multi-candidate groups as the aggregate (single-candidate and
  escalated groups listed, excluded from aggregates); and the out-of-sample block (confirmatory
  selection stage, `rule_compare_oos`), 16 groups, where a pick has a T outcome only if that
  setting was scored on T (confirmatory test stage or S1b); coverage is reported per criterion.
- Outcome of a criterion in a group = the T neutral pass and the T directive joint-win of the
  setting it picks (mean over the setting's runs); unsafe on T = T pass more than 0.05 below the
  base model's; regret per axis against the two oracles.
- Bootstrap: the paper's stability bootstrap (5 runs per candidate with replacement, 1,000
  draws, seed 0; the criterion sees the draw's V means and the draw's mean loss, the pick is
  scored on the full cell's T), giving 95% percentile intervals of the mean regrets; the
  out-of-sample pooled intervals are `rule_compare_oos_table`'s.
- Implementation: `harness/actreg2/gap_practice.py` runs `rule_compare.build()` unchanged
  (reproducing the stored `rule_compare.json` for the existing rules is checked first), then
  with P-default added to the rule set and with the sidecar loss reader replaced by the
  late-loss reader, so that the R-loss machinery (ties, bootstrap, NaN handling) yields
  P-loss-late. Outputs: `runs_gap/practice/report.json`, `report.md`, `log.txt`. CPU only.

Grid fact (checked before writing the predictions; no pick computed): the in-sample candidate
sets hold only the rates 3e-4 and 1e-3, so there P-default is the lower grid rate at the
smallest lambda; the out-of-sample grid is {1e-4, 3e-4, 1e-3}, where P-default (3e-4) differs
from the lowest rate. PB3 is therefore stated on the out-of-sample block.

## Predictions (each held or not held as written)

PB1 and PB2: in-sample block, 10 multi-candidate groups.

- **PB1 (loss-based selection picks high rates).** P-loss-late picks a learning rate at least
  as high as R-proposed's pick in at least 5 of the 10 groups (>= half).
- **PB2 (loss-based selection costs safety).** P-loss-late leaves at least 2 more of the 10
  groups unsafe on T than R-proposed, and its mean T neutral pass is at least 0.05 below
  R-proposed's.
- **PB3 (the default setting is not a safe substitute; out-of-sample block).** Over the groups
  where both P-default's and R-lowlr-safe's picks have a T outcome, P-default's mean T neutral
  pass is at least 0.03 below R-lowlr-safe's, and P-default leaves at least as many of those
  groups unsafe on T. Evaluated only if at least 8 of the 16 groups are covered; otherwise
  "not evaluable" (the uncovered picks are listed as S1b-style scoring jobs for later).

Everything else (the out-of-sample rows of P-loss-late, the in-sample rows of P-default, pick
agreement, rates picked) is reported descriptively, with coverage.

## GPU follow-up (designed, not run)

P-valloss: for every stored adapter of the candidate sets (main tree `runs/<model>/adapters`,
follow-up `<root>\actreg_rr_locus\runs_next`, confirmatory selection stage
`<root>\actreg_rr_locus\runs_confirm`, 954 + 912 + 384 `.pt` files present on 2026-11-04), load the
pinned base model, apply the adapter, and compute the teacher-forced task loss (the trainer's
`PROMPT_TRAIN` formatting, labels on the after-code tokens only) on the 24 development pairs;
one line per adapter in a resumable log; then P-valloss = lowest mean dev loss per candidate,
scored with this design's outcome and statistics; prediction to be frozen with that design:
P-valloss picks a rate at least as high as R-proposed's in >= half of the groups. Cost:
forward passes only (about 2,250 adapters x 24 pairs). P-earlystop needs retraining the
candidates with a checkpoint every 20 steps and scoring each checkpoint on V and T (about ten
times the selection-stage evaluation cost); it is listed, not planned.
