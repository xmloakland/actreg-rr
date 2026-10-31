# s6: probe-ranked layer selection (v1 frozen 2026-10-31 tag s6-design-v1; v2 below adopts the methodologist's
# memo, also before any ranking or s6 cell ran; tag s6-design-v2)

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
rank with depth, the ranking by the alpha-renamed AUC (C2, paper 1's stricter control; sensitivity only, no
arms), the AUC gain from layer d-1 to d (exploratory: where cohesion becomes readable, not where it is written).
Stability (v2, `python -m actreg2.probe_boot`, CPU, B = 100 bootstrap resamples of the 96 pairs on the cached
features): per k, each layer's probability of being in the top k and the mean Jaccard of bootstrap top-k with
the frozen top-k. Rule: mean Jaccard < 0.5 at k declares the ranking at that k indistinguishable from noise,
and the top-k arm at that k is reported as "an arbitrary k-set from near-tied layers", not as probe-selected.
How the claim reads (v2): if Spearman(rank, depth) <= -0.8 or top-k equals the last k layers, Gap is reported
as "deepest-k vs random-k" and no claim is made that the probe, rather than depth, selects useful layers.

## Arms (qwen3b, sc2_3b; seeds 700, 701; V and T, both prompts)
LoRA r8 alpha 16 (F2, all attention and MLP projections) restricted to a decoder-layer set, 200 steps,
batch 1, lr in {3e-4, 1e-3}:
- top-k: the k best-ranked layers, k in {1, 3, 5, 10, 15};
- random-k: 3 draws per k for k in {1, 3, 5, 10} (v2: none at k = 15, where a random set shares about half
  its layers with top-15 by construction), uniform without replacement over all decoder layers
  (`factors_jobs.random_layers`, seed 20261031 + 1000k + draw; fixed before the ranking exists);
- last-k (v2, depth-matched control): the k deepest layers, for k in {1, 3, 5}, only where they differ from
  top-k (if equal, top-k is itself last-k and the depth reading above applies);
- all: every layer (the s5 F2@all trainings at the same lrs and seeds, same harness commit f0fd789 code
  path, shared, not rerun);
- base (k = 0): the base model cells already run.
Dose check (v2, done before freezing): one-layer LoRA at 1e-3 already moves qwen3b strongly (s5 F2@L25
seed 700: T neutral pass 0.861 at 3e-4 -> 0.028 at 1e-3), so small k is not under-dosed; no 3e-3 arm.

## Analysis (per model unless pooled; written before any result)
- lr per (model, layer set): K's rule from DESIGN.md on the V cells (mean over seeds): among lrs whose V
  neutral pass >= base V neutral pass - 0.05, the highest V directive joint (ties: lower lr). A set with
  no safe lr is reported "nothing safe" and enters the curves at its lower lr (intention to treat).
- Primary outcome: T directive joint at the selected lr. Secondary: T neutral pass, T neutral joint,
  copy-excluded refactor rate (post hoc classifiers as in DESIGN.md).
- Curves: top(k), last(k), random(k) = mean over draws and seeds; k = 0 (base), 1, 3, 5, 10, 15, all.
  Random(k) is not nested across k and is reported point by point. A k where top and random are both
  within 0.05 of base is reported "floor, uninformative".
- Gap(k) = top(k) - random(k); Gap_last(k) = top(k) - last(k). CIs by hierarchical bootstrap: draws,
  then seeds, then tasks (paired across arms). Random(1) rests on 3 single layers: stated as coarse.
  Each random draw's overlap with top-k is reported.
- Resolution (memo): with 36 paired tasks and 2 seeds the minimum detectable Gap is about 0.15-0.18;
  smaller differences are reported as not resolved, never as equal.
- k* = the smallest k from which every larger k (including all) is within 0.10 of the all arm, for top
  and random separately, with its bootstrap distribution.
- Both lrs are also reported unselected (sensitivity).

## Predictions (each reported held / not held / not resolved)
S6-1 (more layers): all - k=1 >= 0.10 in T directive joint, for top and random, on both models.
S6-2 (confirmatory, the single contrast): Gap pooled over k in {1, 3} and both models has a 95% CI lower
     bound > 0 (the ranking, or depth where S6 reads as depth, beats random when few layers adapt).
S6-3 (equivalence at large k): at k = 10 the 90% CI of Gap lies within +-0.15 on both models; otherwise
     "not resolved".
S6-4 (levelling off): k* <= 10 for top-k on both models.
S6-5 (safety): at the selected lr, T neutral pass >= base T neutral pass - 0.10 for every k.
(v1's S6-2 at the 0.05 line and its third-seed window were below the design's resolution: replaced.)

## Third seed rule (v2)
Seed 702 only for the S6-2 contrast (top and random at k in {1, 3}, both models), and only if its 95% CI
straddles 0 after seeds 700-701; capped at 4 GPU-hours. Otherwise no third seed.

## Order
After the round-3 chain ends: rankings for 4 models, then `--study s6 --seeds 700,701` (qwen3b first),
probe_boot on CPU alongside, then the third-seed cells if the rule fires, then the actreg3 patching study.
