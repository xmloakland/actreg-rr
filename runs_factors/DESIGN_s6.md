# s6: probe-ranked layer selection (frozen 2026-10-31, before any s6 cell or ranking run)

Question (the author's, 2026-10-31): a linear probe separates low- from high-cohesion code at every
layer with a high AUC (paper 1). If the layers are ranked by that AUC and only the top 1, 3, 5, 10 or 15
are fine-tuned, how does accuracy change with k, at what k does it level off, and does the ranking beat
the same number of randomly chosen layers?

Everything not stated here is as in `DESIGN.md` (Common; selection rule; outcomes).

## Ranking (`python -m actreg2.probe_rank --model M`, written once per model, never overwritten)
Paper 1's stage-0 protocol unchanged (stage0_read_controls.py): the 170-pair Extract-Class corpus, the
same 120-pair sample and 24-pair held-out split (seed 42; checked identical to holdout_split.json),
last-token hidden state, standardized logistic regression, 5-fold GroupKFold by pair. Change: every
hidden state 1..n_layers is probed (paper 1 probed four). Hidden state h ranks decoder layer h - 1.
Key: mean C0 AUC over 5 group-shuffled 5-fold repeats; ties by the alpha-renamed (C2) AUC, then the
deeper layer. Reproduction check: plain GroupKFold AUC at paper 1's four layers vs paper 1's values.
Models: qwen3b, sc2_3b (study), granite3b, qwen7b (ranking profile only).
Reported with the ranking: AUC profile with SD across repeats, top-k overlap across repeats, Spearman of
rank with depth (a ranking that equals "the deepest layers" is reported as such: then top-k vs random
also contrasts late vs spread layers).

## Arms (qwen3b, sc2_3b; seeds 700, 701; V and T, both prompts)
LoRA r8 alpha 16 (F2, all attention and MLP projections) restricted to a decoder-layer set, 200 steps,
batch 1, lr in {3e-4, 1e-3}:
- top-k: the k best-ranked layers, k in {1, 3, 5, 10, 15};
- random-k: 3 draws per k, uniform without replacement over all decoder layers
  (`factors_jobs.random_layers`, seed 20261031 + 1000k + draw; fixed now, before the ranking exists);
- all: every layer (the s5 F2@all trainings at the same lrs and seeds, shared, not rerun).
Dry run (prior + measured qwen3b rates): ~30 GPU-hours with seeds 700-701.

## Analysis (per model; written before any result)
- lr per (model, layer set): K's rule from DESIGN.md on the V cells (mean over seeds): among lrs whose V
  neutral pass >= base V neutral pass - 0.05, the highest V directive joint (ties: lower lr). A set with
  no safe lr is reported "nothing safe" and enters the curves at its lower lr (intention to treat).
- Primary outcome: T directive joint at the selected lr. Secondary: T neutral pass, T neutral joint,
  copy-excluded refactor rate (post hoc classifiers as in DESIGN.md).
- Curves: top(k) and random(k) = mean over draws and seeds; k = 1, 3, 5, 10, 15, all.
- Gap(k) = top(k) - random(k), 95% bootstrap CI resampling tasks (paired) and seeds, draws kept.
- Levelling-off point k* = the smallest k whose curve value is >= the curve's maximum - 0.05, for top and
  random separately.
- Both lrs are also reported unselected (sensitivity).

## Predictions (each reported held / not held)
S6-1 (more layers): all - k=1 >= 0.10 in T directive joint, for top and random, on both models.
S6-2 (ranking helps only when few layers adapt): Gap >= 0.05 at k = 1 or 3 on at least one model, and
     |Gap| < 0.05 at k >= 10 on both models.
S6-3 (levelling off): k* <= 10 for top-k on both models.
S6-4 (safety): at the selected lr, T neutral pass >= base T neutral pass - 0.10 for every k.

## Third seed rule
After seeds 700-701: seed 702 runs for every (model, k) whose |Gap| is in [0.025, 0.10] (not separated
from the 0.05 line).

## Order
After the round-3 chain ends: rankings for 4 models, then `--study s6 --seeds 700,701` (qwen3b first),
then the third-seed cells, then the actreg3 patching study.
