# G3: LoRA rank at the selected learning rate (frozen 2026-11-05 before any study cell; tag rank-design-v1)

The methodologist's memo (M1-M4, S1-S6) is applied in this version. No study cell, no gate cell and
no smoke cell has run: a GPU smoke was started on 2026-11-04 but never got the GPU lock and was
stopped; its stdout and log held only lock-wait lines (checked: no TRAIN/EVAL/summary line) and were
deleted (S1). Timing comes from the first rank-32 job of the run itself.

Question (gap G3 of Paper K, <root>\actreg3\.claude\work\2026-11-04-gap-closing\round2\PLAN.md): every LoRA
cell in K used rank 8 (alpha 16). Is K's selected rate still safe, and is rank a choice that matters, when
the rank changes? A reviewer's version: "you never varied the most common LoRA knob; maybe your safe rate
is only safe at r8". K's verdicts this extends: K3 held (the rate explains more variance than the other
choice), and choices still matter (one-layer LoRA far safer than all-layer on StarCoder2).

Everything not stated here is as in `runs_factors/DESIGN.md` (Common; outcomes; base cells), and the code
path is the factor studies' (`factors_train.train_fx`, `factors_run.FxSession`), by import. EXPLORATORY with
respect to the registered replication; its own predictions, frozen below.

## Scope (sized to the shared GPU queue: about 3 GPU-hours on the RTX 3090)
- **Rank r in {4, 8, 16, 32}, alpha = 2r** (scale alpha/r = 2). K's r8 alpha 16 is alpha = 2r, so the rank-8
  cells ARE K's F2@all cells (shared by key). alpha = 2r is a common practitioner convention. With alpha/r
  fixed, Adam's per-step change of B A grows with r at a fixed lr: under alpha = 2r, "rank" includes a
  larger update. The scale arm below separates the two.
- **Scale arm (M2)**: qwen3b, r32, alpha 32 (scale 1, about 2 x sqrt(8/32)), lr 1e-4, seeds 700-702.
  Contrasts: r32(scale 2) - r32(scale 1) = the step-size effect at fixed rank; r32(scale 1) - r8 = the
  rank effect at about matched update size. Manipulation check: the scale-1 arm's mean final edit norm
  within +-25% of r8's at 1e-4; if not, the second contrast is reported as a scale contrast only.
- All-layer LoRA (F2: q/k/v/o and the MLP projections of every decoder layer; StarCoder2's c_fc/c_proj),
  task-only objective (lambda 0), Adam, constant lr, batch size 1, 200 steps. T tasks (36), both prompts.
  No V cells, no selection: the rate is K's V-selected F2@all rate (k_report.md, s5), fixed, as in s7.
- **Rates.** qwen3b: 1e-4 (selected; ranks 4, 8, 16, 32 and the scale arm; seeds 700-702) and 3e-4 (the next
  rate up in S5's grid; ranks 4, 8, 32; seeds 700-701; r16 dropped to pay for the scale arm). At r8, 3e-4 has
  T neutral pass 0.569, above base - 0.10 = 0.511, so the larger update at higher rank can push it over.
  sc2_3b: 3e-4 (selected; ranks 4, 8, 16, 32; seeds 700-702) only. At r8 its all-layer LoRA is already
  below base on T at every rate (0.40-0.47 at 3e-5..3e-4 vs base 0.778; 1e-3: 0.000), so its R3/R4 are read
  in an already-unsafe regime (S6) and a neighbour rate is not informative.
- **Models**: qwen3b and sc2_3b, the pair of every K factor study (S5, s6, s7) and the pair on which LoRA
  placement mattered. granite3b and qwen7b do not fit; the claim is stated for these two models only.
- Run order (`gap_rank_jobs.PLAN`): qwen3b 1e-4, sc2_3b 3e-4, qwen3b 3e-4 last (dropped first on budget).

Cells: 5 + 4 + 3 = 12; trainings 15 + 12 + 6 = 33.

## Shared cells (reused by key, never rerun, while the gate passes)
Rank 8 is built with `FSpec("F2", lr)`: K's training key (`fx__<m>__F2@all__bs1__st200__lr<lr>__s<seed>`)
and T eval keys; other arms carry rank and alpha in the key (`F2r16@all`, `F2r32a32@all`). Read from
`runs_factors/` (read only), as are the base cells (`fxA__base-<m>__<prompt>`).
- shared: 7 r8 trainings with their 14 T cells (qwen3b 1e-4 s700/701, qwen3b 3e-4 s700/701, sc2_3b 3e-4
  s700/701/702) and the 4 base cells;
- new: 26 trainings (qwen3b 1e-4: 13 incl. r8 s702 and the scale arm; sc2_3b: 9; qwen3b 3e-4: 4) and
  52 T cells. Prior estimate (`--dry-run`) 2.82 GPU-hours plus the gate 0.39 = 3.2 > the 3-hour budget:
  the neighbour row (last in order) is expected to be cut in part, which the report states.

## Reproduction gate (M3; after the tag, before any study cell; `gap_rank_repro`, runs_gap/rank/repro/)
Rerun qwen3b r8 1e-4 s700 and sc2_3b r8 3e-4 s700 with their 2 T cells each, and the base T cells of both
models under both prompts. Pass: order_head identical; loss_trace relative difference <= 1e-4 at every
step; final edit norm within 1%; per-task neutral pass (neutral prompt) and directive joint (directive
prompt) identical on >= 35 of 36 tasks per prompt; base T cells 36 of 36. The git diff f0fd789..rank-design-v1
on the code path is recorded (repro/code_diff.json). Fail action (pre-registered): all 7 r8 trainings and
14 T cells are rerun in this study's tree and used in the contrasts; K's r8 values are reported beside
them, not in them; a failing base part also reruns the base cells; the neighbour row is dropped first if
this exceeds the budget.

## Outcomes and statistics (as the factor studies)
Per cell: T neutral pass (safety), T directive joint (usefulness), the secondary outcomes of `fx_cells`
(exploratory); mediators from the sidecars: final edit norm sqrt(sum ||scale B A||_F^2), final training
loss, n_params. Intervals: hierarchical percentile bootstrap, seeds then the 36 T tasks, paired across the
cells compared (`fx_stats.hier_arm`, B = 10000, seed 20261103); the base model resampled over tasks only.
Order check (S4): within a (model, seed), every training's order_head (incl. shared r8) is identical;
a mismatch is reported first and invalidates the paired reading.
**Resolution.** 36 tasks; three seeds (two at the neighbour). Minimum detectable difference about
0.13-0.15 (0.15-0.18 at the neighbour). The simulation below gives R3's operating characteristics.

## Predictions and contrasts
Three-way rule as stated per item; every per-contrast verdict is reported beside the combined one (S5).
Combined: not held if any part is not held, held if every part is held, else not resolved.
- **R1 (descriptive, no verdict; M1)**, qwen3b: two paired contrasts with 95% hierarchical intervals,
  worded literally "a 3x rate step vs an 8x rank step under alpha = 2r": (3e-4 - 1e-4, averaged over
  ranks 4, 8, 32, seeds 700-701) and (r32 - r4 at 1e-4, seeds 700-702), T neutral pass (T directive joint
  beside, exploratory).
- **R2 (selected rate safe at every rank)**, qwen3b at 1e-4: for r in {4, 16, 32}, T neutral pass - base T
  neutral pass, 95% interval; held if the lower bound > -0.10, not held if the upper bound < -0.10. The r8
  value is known (K's data), not predicted (S2); the scale arm is descriptive. sc2_3b: no verdict (its r8
  is already 0.32 below base on T); its values vs base are reported.
- **R3 (non-inferiority of safety; M4)**: at the selected rate, for r in {4, 16, 32}, both models:
  T neutral pass(r) - T neutral pass(r8), 90% interval; held if the lower bound > -0.10, not held if the
  upper bound < -0.10, else not resolved. Two-sided +-0.10 descriptive, +-0.05 exploratory. sc2_3b read in
  an already-unsafe regime (S6). Neighbour-rate contrasts exploratory.
- **R4 (equivalence of usefulness)**: as R3 for T directive joint, two-sided +-0.10, 90%; labelled
  "expected not resolved".
- **Scale arm (M2)**: the two contrasts above, 90% intervals, descriptive, with the manipulation check.
- **R5**: (a) manipulation check, not a prediction: at each planned (model, rate) the final edit norm (mean
  over seeds) rises with rank among the alpha = 2r arms (Spearman >= 0.8). (b) prediction: across
  qwen3b's 8 cells, T neutral pass falls with the final edit norm, Spearman <= -0.6 (point estimate, as K2;
  task bootstrap descriptive; "not resolved" only if a sidecar is missing). Within-rate Spearman
  descriptive (S3).
Exploratory throughout (S5): the +-0.05 lines, the neighbour contrasts, the directive sensitivity of R1,
the secondary outcomes.

## R3 operating characteristics (simulated on CPU before the freeze; `gap_rank_sim`, r3_simulation.json)
K's per-task r8 neutral pass at the selected rate as p_t (qwen3b mean 0.653 over seeds 700-701, 23 of 36
tasks deterministic; sc2_3b 0.454 over 700-702, 20 deterministic); each simulated seed Bernoulli(p_t), the
rank arm Bernoulli(p_t x (1 - delta / mean p)); 3 seeds per arm; the frozen rule and bootstrap
(B = 2000 in the simulation, 1000 simulations per cell, seed 20261105).

| model | true r - r8 | P(held) | P(not resolved) | P(not held) |
|---|---|---|---|---|
| qwen3b | 0.00 | 0.494 | 0.506 | 0.000 |
| qwen3b | -0.05 | 0.102 | 0.898 | 0.000 |
| qwen3b | -0.10 | 0.005 | 0.985 | 0.010 |
| sc2_3b | 0.00 | 0.442 | 0.558 | 0.000 |
| sc2_3b | -0.05 | 0.105 | 0.894 | 0.001 |
| sc2_3b | -0.10 | 0.013 | 0.978 | 0.009 |

Reading: one contrast reaches "held" about half the time when rank truly does not matter, and almost
never when it costs 0.10; "not held" needs a cost well beyond 0.10. With three contrasts per model, the
combined R3 is expected to be "not resolved" unless rank is truly neutral and the data cooperate. The
model ignores between-seed correlation within a task beyond p_t, so it is approximate.

## Not covered (stated in the paper as open)
LoRA batch size (K6 remains F1-only); rates below 1e-4 or per-rank selection; V-based selection; fixed
alpha = 16 beyond the one scale arm, and rsLoRA; granite3b and qwen7b; task sets other than the 36 T tasks.

## Budget and run
`python -m actreg2.gap_rank --run --max-hours 3`: waits while runs_gap/classeval/RUN_PENDING exists (G1 has
priority), then holds <root>\gpu_lock; runs the gate once, then the study under the remaining budget, stopping
cleanly before a job that would exceed it. Priors: medians of K's F2@all r8 jobs (training 85.2 s qwen3b /
58.5 s sc2_3b; a T cell 156.2 / 111.0 s), guessed rank factors up to 1.15 at r32.

## Files
Code: harness/actreg2/gap_rank.py (CLI, routing, runner, GPU lock), gap_rank_jobs.py (plan, cells, keys,
costs), gap_rank_repro.py (gate), gap_rank_report.py (report), gap_rank_sim.py (R3 simulation); tests
harness/tests/test_gap_rank.py. Small results: runs_gap/rank/<model>/cells/, <model>/sidecars/, repro/,
ledger.jsonl, logs/, report.json/.md. Adapters: <root>\actreg_gap\rank\. Never written: runs, runs_confirm*,
runs_s1b, runs_next, runs_factors.
