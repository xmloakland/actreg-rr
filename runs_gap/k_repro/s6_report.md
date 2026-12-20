# s6: probe-ranked layer selection (DESIGN_s6.md v2, frozen 2026-10-31)

Command: `python -m actreg2.s6_report --out ../runs_factors/s6_report.json` (CPU only). Harness HEAD at run time 08da0e918424eeea3343dc8a745e9612616075a2 (the report code is committed together with this report); inputs <root>\actreg_rr\runs_factors; seeds [700, 701]; hierarchical bootstrap B = 10000, seed 20261103.

## Verdicts (at the selected lr)

| prediction | verdict | basis |
|---|---|---|
| S6-1 more layers | not held | per model (all - k=1 >= 0.10, top and random): {'qwen3b': False, 'sc2_3b': True} |
| S6-2 confirmatory | not resolved | pooled Gap(1,3) -0.027 [-0.113, 0.061] |
| S6-3 equivalence at k=10 | not resolved | 90% CI within +-0.15: {'qwen3b': False, 'sc2_3b': False} |
| S6-4 levelling off | not held | k* top <= 10: {'qwen3b': True, 'sc2_3b': False} |
| S6-5 safety | not held | arms below base - 0.10: {'qwen3b': {'random10': 0.486, 'top15': 0.444}, 'sc2_3b': {'top1': 0.083, 'random1': 0.449, 'top3': 0.083, 'last3': 0.611, 'random3': 0.361, 'top5': 0.083, 'last5': 0.556, 'random5': 0.292, 'top10': 0.056, 'random10': 0.454, 'top15': 0.458, 'all': 0.542}} |

S6-2 wording: the pooled contrast combines qwen3b (k=1: deepest-k vs random-k, arbitrary k-set; k=3: deepest-k vs random-k, arbitrary k-set) and sc2_3b (k=1: probe-ranked vs random-k, arbitrary k-set; k=3: probe-ranked vs random-k, arbitrary k-set). Where the top-k arm is an arbitrary k-set, Gap compares near-tied layers chosen by a noisy ranking with random layers, not a probe-selected set.

## Readings

- Seeds 700 and 701. The s6 third-seed rule (seed 702 for the S6-2 contrast only if its CI straddles 0) ran no cell; the few seed-702 cells that exist for s6 keys are trainings shared with s4 / s5 third seeds (all, last1) and are not used, so that every arm rests on the same two seeds.
- Hierarchical bootstrap (B = 10000, seed 20261103): per replicate the 36 T tasks are resampled once and the 2 seeds once, both shared by every arm and both models (paired across arms); the 3 random draws are resampled with replacement per (model, k). Within a replicate an arm = mean over the resampled draws of the mean over the resampled seeds of the task-weighted mean. The selected lr of every layer set is held fixed (selection is on V, the outcome on T).
- A layer set with no safe lr enters at its lower lr (3e-4), as the design says (intention to treat).
- S6-2: Gap pooled = the equal-weight mean of Gap(1), Gap(3) on qwen3b and sc2_3b; held = 95% CI lower bound > 0, not held = upper bound < 0, otherwise not resolved.
- S6-3: held when the 90% CI of Gap(10) lies within +-0.15 on both models; otherwise "not resolved", literally as written, also when an interval lies wholly outside the band.
- k*: the curve includes k = 0 (the base model); "within 0.10" is |value - all| <= 0.10; "from which" includes k itself; when no k qualifies k* = all (counted as > 10). S6-1 and S6-4 are decided on the point estimates; the bootstrap is shown beside them.
- S6-5: every arm at every k (top-k, last-k, random-k as its mean over draws, all) against the base T neutral pass - 0.10; single random draws below the line are listed but do not decide.
- Floor: a k where top(k) and random(k) are both within 0.05 of base (point estimates).
- Depth reading (v2): Spearman(rank, depth) <= -0.8, or top-k equal to the last k layers, makes Gap read as "deepest-k vs random-k"; then no claim is made that the probe, rather than depth, selects layers.
- Stability (v2): where probe_boot's mean Jaccard at k < 0.5 the top-k arm is "an arbitrary k-set from near-tied layers", not probe-selected.
- Resolution (memo): the minimum detectable Gap is about 0.15-0.18; a Gap whose 95% CI covers 0 is reported as not resolved, never as equal.

## How the claim reads

- qwen3b: Spearman(rank, depth) = -0.918, so Gap reads as "deepest-k vs random-k"; top-k equals last-k at k = [10]; mean Jaccard by k: {1: 0.29, 3: 0.45, 5: 0.67, 10: 0.79, 15: 0.88}.
- sc2_3b: Spearman(rank, depth) = -0.760, so Gap reads as "probe-ranked vs random-k"; top-k equals last-k at k = none; mean Jaccard by k: {1: 0.12, 3: 0.17, 5: 0.23, 10: 0.53, 15: 0.65}.

## Selected lr per layer set

| set | selected lr | safe |
|---|---|---|
| s6.qwen3b.top1 | 0.0003 | True |
| s6.qwen3b.last1 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.rand1d0 | 0.0003 | True |
| s6.qwen3b.rand1d1 | 0.0003 | True |
| s6.qwen3b.rand1d2 | 0.0003 | True |
| s6.qwen3b.top3 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.last3 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.rand3d0 | 0.001 | True |
| s6.qwen3b.rand3d1 | 0.001 | True |
| s6.qwen3b.rand3d2 | 0.0003 | True |
| s6.qwen3b.top5 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.last5 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.rand5d0 | 0.0003 | True |
| s6.qwen3b.rand5d1 | 0.001 | True |
| s6.qwen3b.rand5d2 | 0.001 | True |
| s6.qwen3b.top10 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.rand10d0 | 0.001 | True |
| s6.qwen3b.rand10d1 | 0.0003 | True |
| s6.qwen3b.rand10d2 | 0.001 | True |
| s6.qwen3b.top15 | 0.0003 | nothing safe (enters at lower lr) |
| s6.qwen3b.all | 0.0003 | True |
| s6.sc2_3b.top1 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.last1 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand1d0 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand1d1 | 0.0003 | True |
| s6.sc2_3b.rand1d2 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.top3 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.last3 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand3d0 | 0.0003 | True |
| s6.sc2_3b.rand3d1 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand3d2 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.top5 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.last5 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand5d0 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand5d1 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand5d2 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.top10 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand10d0 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand10d1 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.rand10d2 | 0.0003 | nothing safe (enters at lower lr) |
| s6.sc2_3b.top15 | 0.0003 | True |
| s6.sc2_3b.all | 0.0003 | True |

## qwen3b: Gap, Gap_last, k*

| k | Gap(k) [95%] (90%) | reads as | top-k arm | draw overlap with top-k | floor | Gap_last(k) [95%] |
|---|---|---|---|---|---|---|
| 1 | 0.019 [-0.148, 0.194] (90% [-0.120, 0.167]) | deepest-k vs random-k | top-1 = an arbitrary k-set from near-tied layers (Jaccard 0.29) | [0, 0, 0] | False | 0.264 [0.083, 0.444] |
| 3 | -0.037 [-0.231, 0.222] (90% [-0.199, 0.167]) | deepest-k vs random-k | top-3 = an arbitrary k-set from near-tied layers (Jaccard 0.45) | [1, 0, 1] | False | 0.069 [-0.083, 0.222] |
| 5 | -0.019 [-0.111, 0.102] (90% [-0.097, 0.074]) | deepest-k vs random-k | top-5 (Jaccard 0.67) | [2, 0, 2] | False | 0.167 [0.028, 0.306] |
| 10 | -0.042 [-0.176, 0.083] (90% [-0.153, 0.065]) | deepest-k vs random-k | top-10 (Jaccard 0.79) | [3, 3, 2] | False | - |
| 15 | - | - | top-15 (Jaccard 0.88) | - | - | - |

k* top: 1 (P(k* <= 10) = 0.50; 0: 0.14, 1: 0.12, 3: 0.02, 5: 0.14, 10: 0.09, 15: 0.06, all: 0.43). k* random: 1 (P(k* <= 10) = 0.64; 0: 0.09, 1: 0.12, 3: 0.16, 5: 0.11, 10: 0.15, all: 0.36).
all - top(1): 0.028 [-0.194, 0.222]; all - random(1): 0.046 [-0.231, 0.315].

### qwen3b: curves (point estimates)

qwen3b, T directive joint (base 0.333, all 0.458):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.431 | 0.167 | 0.412 (0.500, 0.333, 0.403) |
| 3 | 0.403 | 0.333 | 0.440 (0.458, 0.319, 0.542) |
| 5 | 0.528 | 0.361 | 0.546 (0.569, 0.500, 0.569) |
| 10 | 0.472 | - | 0.514 (0.486, 0.528, 0.528) |
| 15 | 0.486 | - | - |

qwen3b, T neutral pass (base 0.611, all 0.569):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.806 | 0.611 | 0.644 (0.681, 0.444, 0.806) |
| 3 | 0.528 | 0.583 | 0.542 (0.389, 0.542, 0.694) |
| 5 | 0.653 | 0.639 | 0.718 (0.903, 0.569, 0.681) |
| 10 | 0.514 | - | 0.486 (0.431, 0.625, 0.403) |
| 15 | 0.444 | - | - |

qwen3b, T neutral joint (base 0.000, all 0.569):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.000 | 0.000 | 0.000 (0.000, 0.000, 0.000) |
| 3 | 0.000 | 0.014 | 0.403 (0.361, 0.153, 0.694) |
| 5 | 0.014 | 0.056 | 0.306 (0.028, 0.569, 0.319) |
| 10 | 0.042 | - | 0.486 (0.431, 0.625, 0.403) |
| 15 | 0.444 | - | - |

qwen3b, T directive copyex (base 0.917, all 0.847):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.958 | 0.653 | 0.995 (1.000, 0.986, 1.000) |
| 3 | 0.931 | 0.931 | 0.912 (0.958, 0.778, 1.000) |
| 5 | 1.000 | 0.875 | 1.000 (1.000, 1.000, 1.000) |
| 10 | 1.000 | - | 0.991 (0.986, 0.986, 1.000) |
| 15 | 1.000 | - | - |

## sc2_3b: Gap, Gap_last, k*

| k | Gap(k) [95%] (90%) | reads as | top-k arm | draw overlap with top-k | floor | Gap_last(k) [95%] |
|---|---|---|---|---|---|---|
| 1 | -0.046 [-0.231, 0.167] (90% [-0.204, 0.120]) | probe-ranked vs random-k | top-1 = an arbitrary k-set from near-tied layers (Jaccard 0.12) | [0, 0, 0] | False | 0.042 [-0.250, 0.333] |
| 3 | -0.042 [-0.232, 0.148] (90% [-0.194, 0.120]) | probe-ranked vs random-k | top-3 = an arbitrary k-set from near-tied layers (Jaccard 0.17) | [1, 0, 0] | False | 0.111 [-0.028, 0.250] |
| 5 | -0.032 [-0.259, 0.148] (90% [-0.222, 0.130]) | probe-ranked vs random-k | top-5 = an arbitrary k-set from near-tied layers (Jaccard 0.23) | [1, 2, 0] | False | 0.014 [-0.194, 0.194] |
| 10 | -0.139 [-0.324, 0.037] (90% [-0.296, 0.014]) | probe-ranked vs random-k | top-10 (Jaccard 0.53) | [5, 4, 3] | False | - |
| 15 | - | - | top-15 (Jaccard 0.65) | - | - | - |

k* top: 15 (P(k* <= 10) = 0.02; 1: 0.00, 3: 0.00, 5: 0.01, 10: 0.00, 15: 0.76, all: 0.21). k* random: all (P(k* <= 10) = 0.43; 0: 0.02, 1: 0.06, 3: 0.06, 5: 0.07, 10: 0.22, all: 0.57).
all - top(1): 0.208 [0.000, 0.472]; all - random(1): 0.162 [-0.028, 0.343].

### sc2_3b: curves (point estimates)

sc2_3b, T directive joint (base 0.583, all 0.514):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.306 | 0.264 | 0.352 (0.458, 0.264, 0.333) |
| 3 | 0.347 | 0.236 | 0.389 (0.458, 0.319, 0.389) |
| 5 | 0.361 | 0.347 | 0.394 (0.486, 0.333, 0.361) |
| 10 | 0.264 | - | 0.403 (0.472, 0.278, 0.458) |
| 15 | 0.458 | - | - |

sc2_3b, T neutral pass (base 0.778, all 0.542):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.083 | 0.806 | 0.449 (0.528, 0.444, 0.375) |
| 3 | 0.083 | 0.611 | 0.361 (0.417, 0.319, 0.347) |
| 5 | 0.083 | 0.556 | 0.292 (0.319, 0.333, 0.222) |
| 10 | 0.056 | - | 0.454 (0.431, 0.417, 0.514) |
| 15 | 0.458 | - | - |

sc2_3b, T neutral joint (base 0.028, all 0.542):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.056 | 0.778 | 0.296 (0.222, 0.333, 0.333) |
| 3 | 0.083 | 0.569 | 0.259 (0.250, 0.181, 0.347) |
| 5 | 0.083 | 0.542 | 0.292 (0.319, 0.333, 0.222) |
| 10 | 0.056 | - | 0.449 (0.417, 0.417, 0.514) |
| 15 | 0.458 | - | - |

sc2_3b, T directive copyex (base 0.806, all 0.903):

| k | top | last | random (draws) |
|---|---|---|---|
| 1 | 0.681 | 0.986 | 0.810 (0.917, 0.736, 0.778) |
| 3 | 0.972 | 0.972 | 0.972 (0.986, 0.944, 0.986) |
| 5 | 0.972 | 0.944 | 0.944 (0.986, 1.000, 0.847) |
| 10 | 0.694 | - | 0.903 (0.958, 0.792, 0.958) |
| 15 | 0.986 | - | - |

## Sensitivity: both lrs unselected

### lr 0.0003

Pooled Gap(1,3): -0.031 [-0.113, 0.045].

| prediction | verdict | basis |
|---|---|---|
| S6-1 more layers | not held | per model (all - k=1 >= 0.10, top and random): {'qwen3b': False, 'sc2_3b': True} |
| S6-2 confirmatory | not resolved | pooled Gap(1,3) -0.031 [-0.113, 0.045] |
| S6-3 equivalence at k=10 | not resolved | 90% CI within +-0.15: {'qwen3b': True, 'sc2_3b': False} |
| S6-4 levelling off | not held | k* top <= 10: {'qwen3b': True, 'sc2_3b': False} |
| S6-5 safety | not held | arms below base - 0.10: {'qwen3b': {'top15': 0.444}, 'sc2_3b': {'top1': 0.083, 'random1': 0.449, 'top3': 0.083, 'last3': 0.611, 'random3': 0.361, 'top5': 0.083, 'last5': 0.556, 'random5': 0.292, 'top10': 0.056, 'random10': 0.454, 'top15': 0.458, 'all': 0.542}} |

- qwen3b: Gap {1: '0.019 [-0.148, 0.194]', 3: '-0.056 [-0.222, 0.120]', 5: '-0.023 [-0.111, 0.056]', 10: '-0.046 [-0.167, 0.065]'}; k* top 1 (P(k* <= 10) = 0.50; 0: 0.14, 1: 0.12, 3: 0.02, 5: 0.14, 10: 0.09, 15: 0.06, all: 0.43), random 1 (P(k* <= 10) = 0.61; 0: 0.09, 1: 0.11, 3: 0.14, 5: 0.08, 10: 0.19, all: 0.39).
- sc2_3b: Gap {1: '-0.046 [-0.231, 0.167]', 3: '-0.042 [-0.232, 0.148]', 5: '-0.032 [-0.259, 0.148]', 10: '-0.139 [-0.324, 0.037]'}; k* top 15 (P(k* <= 10) = 0.02; 1: 0.00, 3: 0.00, 5: 0.01, 10: 0.00, 15: 0.76, all: 0.21), random all (P(k* <= 10) = 0.43; 0: 0.02, 1: 0.06, 3: 0.06, 5: 0.07, 10: 0.22, all: 0.57).

### lr 0.001

Pooled Gap(1,3): 0.060 [-0.019, 0.154].

| prediction | verdict | basis |
|---|---|---|
| S6-1 more layers | not held | per model (all - k=1 >= 0.10, top and random): {'qwen3b': False, 'sc2_3b': False} |
| S6-2 confirmatory | not resolved | pooled Gap(1,3) 0.060 [-0.019, 0.154] |
| S6-3 equivalence at k=10 | not resolved | 90% CI within +-0.15: {'qwen3b': False, 'sc2_3b': False} |
| S6-4 levelling off | not held | k* top <= 10: {'qwen3b': False, 'sc2_3b': False} |
| S6-5 safety | not held | arms below base - 0.10: {'qwen3b': {'top1': 0.431, 'last1': 0.208, 'top3': 0.458, 'last3': 0.347, 'random3': 0.417, 'top5': 0.292, 'last5': 0.278, 'random5': 0.509, 'top10': 0.278, 'random10': 0.426, 'top15': 0.069, 'all': 0.236}, 'sc2_3b': {'top1': 0.097, 'last1': 0.375, 'random1': 0.366, 'top3': 0.097, 'last3': 0.417, 'random3': 0.282, 'top5': 0.083, 'last5': 0.347, 'random5': 0.231, 'top10': 0.25, 'random10': 0.208, 'top15': 0.222, 'all': 0.0}} |

- qwen3b: Gap {1: '-0.028 [-0.181, 0.111]', 3: '0.097 [-0.037, 0.324]', 5: '0.042 [-0.130, 0.315]', 10: '-0.120 [-0.389, 0.111]'}; k* top 15 (P(k* <= 10) = 0.07; 5: 0.00, 10: 0.07, 15: 0.58, all: 0.34), random all (P(k* <= 10) = 0.14; 0: 0.01, 1: 0.02, 3: 0.00, 5: 0.03, 10: 0.08, all: 0.86).
- sc2_3b: Gap {1: '0.083 [-0.056, 0.231]', 3: '0.088 [-0.102, 0.278]', 5: '0.023 [-0.157, 0.194]', 10: '0.273 [0.028, 0.481]'}; k* top all (P(k* <= 10) = 0.00; 15: 0.25, all: 0.75), random all (P(k* <= 10) = 0.26; 3: 0.00, 5: 0.01, 10: 0.25, all: 0.74).

## Third-seed rule (v2)

Fires (pooled S6-2 95% CI straddles 0): True. Seed-702 s6 contrast cells present: ['s6.qwen3b.top1.lr0.0003', 's6.qwen3b.top1.lr0.001', 's6.qwen3b.rand1d0.lr0.0003', 's6.qwen3b.rand1d0.lr0.001', 's6.qwen3b.rand1d1.lr0.0003', 's6.qwen3b.rand1d1.lr0.001', 's6.qwen3b.rand1d2.lr0.0003', 's6.qwen3b.rand1d2.lr0.001', 's6.qwen3b.top3.lr0.0003', 's6.qwen3b.top3.lr0.001', 's6.qwen3b.rand3d0.lr0.0003', 's6.qwen3b.rand3d0.lr0.001', 's6.qwen3b.rand3d1.lr0.0003', 's6.qwen3b.rand3d1.lr0.001', 's6.qwen3b.rand3d2.lr0.0003', 's6.qwen3b.rand3d2.lr0.001', 's6.sc2_3b.top1.lr0.0003', 's6.sc2_3b.top1.lr0.001', 's6.sc2_3b.rand1d0.lr0.0003', 's6.sc2_3b.rand1d0.lr0.001', 's6.sc2_3b.rand1d1.lr0.0003', 's6.sc2_3b.rand1d1.lr0.001', 's6.sc2_3b.rand1d2.lr0.0003', 's6.sc2_3b.rand1d2.lr0.001', 's6.sc2_3b.top3.lr0.0003', 's6.sc2_3b.top3.lr0.001', 's6.sc2_3b.rand3d0.lr0.0003', 's6.sc2_3b.rand3d0.lr0.001', 's6.sc2_3b.rand3d1.lr0.0003', 's6.sc2_3b.rand3d1.lr0.001', 's6.sc2_3b.rand3d2.lr0.0003', 's6.sc2_3b.rand3d2.lr0.001'].
