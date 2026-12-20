# Configuration factors: the learning-rate route and what else matters (frozen 2026-10-31, before any study cell)

Questions (round 3): Q4 how does the learning rate change the joint (pass AND refactor) rate, by what
route? Q5 do other configuration choices matter once the learning rate is chosen: batch size, training
length, where the edit sits (probe layer, neighbours, last layer), LoRA on all layers vs one layer,
fine-tuning a whole layer, fine-tuning all weights? Board minutes:
<root>\actreg3\.claude\work\2026-10-30-depth-round3\MINUTES.md. Code: harness/actreg2/factors*.py, tests
harness/tests/test_factors.py (144 suite tests pass). Everything is EXPLORATORY with respect to the
registered replication; it is a new study with its own frozen predictions.

## Common
Task-only objective (lambda 0). Training: the harness corpus (90 pairs), Adam, constant lr, batch 1
unless stated, 200 steps unless stated. Seeds 700, 701 (seed 702 added only where stated below).
Decoding and scoring: the harness's (greedy, 448 new tokens, scoring.score_generation). Tasks: V = first
30, T = last 36 (as select_config.py). Base cells for each model on all 66 tasks, both prompts.
Outcomes per cell: neutral pass (safety); directive pass, harness joint (pass and mean LCOM4 reduced);
copy-excluded refactor rate and strict refactor (primary-class LCOM4 reduced AND test-used interface
intact, actreg3 failacct/alias classifiers applied post hoc to the stored generations); the per-task 2x2
under the directive prompt: pass&refactor (joint), pass&no-refactor (copy/keep), fail&refactor,
fail&no-refactor (unscoreable = fail&no-refactor). Mediators: final edit norm, mean edit-output norm,
final training loss. Selection rule (K's): among settings whose V neutral pass >= base V neutral pass -
0.05, the highest V directive joint (ties: lowest lr); "lowest safe lr" = the lowest lr meeting the same
constraint.

## S4 dense learning rate
F1 rank-8 residual edit at each model's probe layer, lr {3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3}, 4
models; F2 all-layer LoRA lr {3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3} on qwen3b and sc2_3b. T, both prompts.
## diag route test
F1 at the probe layer, qwen3b and sc2_3b, lr {2.5e-4, 5e-4, 1e-3, 2e-3}, one 800-step run per (lr, seed)
evaluated at steps 100/200/400/800 (checkpoints equal shorter runs, tested). Equal-product diagonal:
(2e-3,100), (1e-3,200), (5e-4,400), (2.5e-4,800). T, both prompts.
## S5 factors (qwen3b, sc2_3b; V and T, both prompts)
ref F1 bs1 probe layer lr {1e-4,3e-4,1e-3}; batch {4,8} at 200 examples seen, lr x sqrt(b); locus F1 at
probe-3, probe+3, last layer; LoRA locus all / probe layer only / last layer only lr {1e-4,3e-4,1e-3};
one-layer full fine-tuning (probe, last) lr {3e-6,1e-5,3e-5,1e-4}. n_params reported per level.
## fullft (Qwen2.5-Coder-1.5B-Instruct, gate passed: 36/36 base generations reproduced, 17.4 GB)
all weights (8-bit Adam, fp32 master) lr {3e-6,1e-5,3e-5,1e-4}; comparators F1 at layer 19 (~0.72 depth,
no probe exists) and all-layer LoRA lr {1e-4,3e-4,1e-3}. V and T, both prompts.
## Third seed rule
After seeds 700-701: seed 702 runs for every S5/fullft level whose V-selected T joint differs from ref by
< 0.15 (not yet separated), and for S4 at the two lrs bracketing each model's largest drop in neutral pass.

## Predictions (written before any study cell; each reported held / not held)
K1 (S4 shape): for F1 on >= 3 of 4 models, neutral T pass is non-increasing in lr above 1e-4 (Spearman
   < 0 over the lr >= 1e-4 cells) and the copy-excluded refactor rate under the directive prompt rises
   from 3e-5 to 5e-4; the harness joint peaks strictly inside the grid (not at 3e-5 or 2e-3).
K2 (route = update size): on both diag models, the range of neutral T pass along the equal-product
   diagonal is < 0.5 x its range across the same four lrs at 200 steps; and across all diag cells
   neutral pass falls with the final edit norm (Spearman <= -0.6). If K2 fails, per-step size matters.
K3 (lr dominates): in S5, within each model, the lr explains more of the variance of neutral T pass
   across cells than the factor level does (eta-squared of lr within level > eta-squared of level).
K4 (selection still works): the lowest-safe-lr rule applied within each S5 level gives a T neutral pass
   within 0.10 of the level's best T neutral pass for >= 80% of levels.
K5 (probe layer not special): the V-selected T joint at the probe layer does not exceed both the
   probe-3 and probe+3 layers by >= 0.10 on both models.
K6 (batch): at the V-selected lr, bs 4 and 8 are within 0.10 of bs 1 in T joint and T neutral pass.
K7 (LoRA locus): one-layer LoRA (probe or last) at its V-selected lr is within 0.10 of all-layer LoRA in
   T neutral pass; it needs a higher lr to change the output (its lowest lr with directive joint >= base
   + 0.10 is higher than all-layer LoRA's, or none in the grid).
K8 (full FT, 1.5B): full fine-tuning at its V-selected lr does not beat F1 or LoRA on that model by >=
   0.10 in T joint; full fine-tuning drops neutral T pass by >= 0.15 at lr >= 3e-5.
Analyses: descriptive per cell (mean over seeds, per-seed values shown); curves; eta-squared on
cell means; two seeds (three where the rule adds one) are few and stated as such.
