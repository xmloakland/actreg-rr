# Effectiveness of the selected settings on T (RQ3)

Generated 2026-10-18T20:25:23 by `python harness/analysis/effectiveness.py`.
Script: `harness/analysis/effectiveness.py`. Inputs: `runs_confirm/<model>/cells/cfA__base-*.json and cfT__*.json`, `runs_confirm/CONFIRM_RESULTS.json (design.seeds_test, design.n_val, contrasts)`, `runs_confirm2/qwen7b/cells/cfA__base-*.json and cfT__*.json`, `runs_confirm2/DESIGN2.json (seeds_test, n_val)`, `runs_confirm2/CONFIRM2_RESULTS.json (contrasts)`, `paper/manuscript/sections/gen/confirm_test.tex and confirm2_test.tex (cross-check only)`.
Source cells of every number are listed per condition in `effectiveness.json` (`cells`). Conventions: joint-win = test pass AND mean-LCOM4 reduction > 0 (the `joint` field); T = records after the first 30 of each cfA base cell and all records of a cfT cell; intervals are 95% t intervals, over runs (one value per seed) or over the 36 tasks (each task averaged over runs); 'same as base' = output equal to the base model's output for the same task and prompt after `str.strip()` (the convention of `fill_confirm.mechanism`), and 'no-ws' with all whitespace removed; the LCOM4 reduction is pooled over runs x tasks among directive outputs that pass. `diff_sim` is null for an output that does not parse; such records are left out of the mean and counted in `n_missing`. NaN appears only where a value has no definition: the SD and intervals of the base row, which is one cell, not a set of runs.

## Cross-check: ActReg small edit, directive joint-win

| model | ours | 2 dp | confirm_test.tex | tex match | report | report match | delta ours | delta report | delta match |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b | 0.543056 | 0.54 | 0.54 | True | 0.543056 | True | ['0.2097', '0.1916', '0.2279'] | ['0.2097', '0.1916', '0.2279'] | True |
| sc2_3b | 0.576389 | 0.58 | 0.58 | True | 0.576389 | True | ['-0.0069', '-0.0276', '0.0137'] | ['-0.0069', '-0.0276', '0.0137'] | True |
| granite3b | 0.773611 | 0.77 | 0.77 | True | 0.773611 | True | ['0.0792', '0.0695', '0.0889'] | ['0.0792', '0.0695', '0.0889'] | True |
| qwen7b | 0.586111 | 0.59 | 0.59 | True | 0.586111 | True | ['0.0028', '-0.0111', '0.0167'] | ['0.0028', '-0.0111', '0.0167'] | True |
| qwen7b@2 | 0.537500 | 0.54 | 0.54 | True | 0.537500 | True | ['-0.0458', '-0.0546', '-0.0371'] | ['-0.0458', '-0.0546', '-0.0371'] | True |

Neutral 'same as base' share against confirm_mechanism.tex (percent): qwen3b/edit_plain ours 0 tex 0 ok; qwen3b/edit_actreg ours 0 tex 0 ok; qwen3b/edit_sham ours 48 tex 48 ok; sc2_3b/edit_plain ours 4 tex 4 ok; sc2_3b/edit_actreg ours 89 tex 89 ok; sc2_3b/edit_sham ours 79 tex 79 ok; granite3b/edit_plain ours 0 tex 0 ok; granite3b/edit_actreg ours 97 tex 97 ok; granite3b/edit_sham ours 93 tex 93 ok; qwen7b/edit_plain ours 0 tex 0 ok; qwen7b/edit_actreg ours 29 tex 29 ok; qwen7b/edit_sham ours 61 tex 61 ok

## qwen3b (round 1, tree `runs_confirm`, 36 test tasks, seeds 500-519)

| condition | arm | runs | joint-win (sd) | delta vs prompt, runs [95% CI] | delta, tasks [95% CI] | pass | n passing | median red [IQR] | share>0 | share>=1 | same neutral | same neutral no-ws | same directive | diff_sim neu / dir | easy | medium | hard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | cfA base | 1 | 0.333 (--) | -- | -- | 0.333 | 12 | 1.500 [1.500, 1.800] | 1.000 | 0.833 | -- | -- | -- | 0.757 / 0.357 | 0.333 | 0.467 | 0.200 |
| edit_plain | nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003 | 20 | 0.339 (0.058) | +0.006 [-0.022, +0.033] | +0.006 [-0.151, +0.162] | 0.376 | 271 | 1.500 [1.000, 1.500] | 0.900 | 0.760 | 0.000 | 0.000 | 0.000 | 0.596 / 0.360 | 0.350 | 0.630 | 0.043 |
| edit_actreg | nx__qwen3b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 20 | 0.543 (0.039) | +0.210 [+0.192, +0.228] | +0.210 [+0.008, +0.412] | 0.576 | 415 | 1.500 [0.667, 1.500] | 0.942 | 0.684 | 0.003 | 0.003 | 0.006 | 0.621 / 0.290 | 0.892 | 0.910 | 0.037 |
| edit_sham | nx__qwen3b__F1@L25__syn__sham__sel__lam10__lr0.0001 | 20 | 0.321 (0.055) | -0.012 [-0.038, +0.013] | -0.013 [-0.108, +0.083] | 0.337 | 243 | 1.500 [1.500, 1.500] | 0.951 | 0.827 | 0.481 | 0.481 | 0.372 | 0.735 / 0.374 | 0.258 | 0.523 | 0.143 |
| lora_plain | nx__qwen3b__F2@all__syn__task__nogate__lam0__lr0.0001 | 20 | 0.560 (0.045) | +0.226 [+0.205, +0.248] | +0.226 [+0.034, +0.419] | 0.563 | 405 | 1.500 [0.667, 1.500] | 0.995 | 0.748 | 0.000 | 0.000 | 0.000 | 0.675 / 0.432 | 0.908 | 0.887 | 0.093 |
| lora_actreg | nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0003 | 20 | 0.510 (0.075) | +0.176 [+0.141, +0.211] | +0.176 [-0.002, +0.355] | 0.511 | 368 | 1.500 [0.800, 1.500] | 0.997 | 0.723 | 0.004 | 0.004 | 0.000 | 0.483 / 0.361 | 0.842 | 0.843 | 0.043 |

## sc2_3b (round 1, tree `runs_confirm`, 36 test tasks, seeds 500-519)

| condition | arm | runs | joint-win (sd) | delta vs prompt, runs [95% CI] | delta, tasks [95% CI] | pass | n passing | median red [IQR] | share>0 | share>=1 | same neutral | same neutral no-ws | same directive | diff_sim neu / dir | easy | medium | hard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | cfA base | 1 | 0.583 (--) | -- | -- | 0.750 | 27 | 1.000 [0.375, 1.500] | 0.778 | 0.593 | -- | -- | -- | 0.730 / 0.668 | 0.833 | 0.533 | 0.533 |
| edit_plain | nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.0001 | 20 | 0.283 (0.048) | -0.300 [-0.323, -0.277] | -0.300 [-0.523, -0.077] | 0.283 | 204 | 1.500 [0.800, 1.500] | 1.000 | 0.745 | 0.040 | 0.040 | 0.000 | 0.692 / 0.512 | 0.433 | 0.507 | 0.000 |
| edit_actreg | nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0003 | 20 | 0.576 (0.044) | -0.007 [-0.028, +0.014] | -0.007 [-0.139, +0.125] | 0.732 | 527 | 1.500 [0.333, 1.500] | 0.787 | 0.611 | 0.890 | 0.890 | 0.476 | 0.739 / 0.677 | 0.633 | 0.603 | 0.527 |
| edit_sham | nx__sc2_3b__F1@L25__syn__sham__sel__lam10__lr0.0003 | 20 | 0.565 (0.057) | -0.018 [-0.045, +0.009] | -0.018 [-0.158, +0.122] | 0.735 | 529 | 1.500 [0.333, 1.500] | 0.769 | 0.635 | 0.790 | 0.790 | 0.267 | 0.721 / 0.660 | 0.467 | 0.570 | 0.600 |
| lora_plain | nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0003 | 20 | 0.443 (0.098) | -0.140 [-0.186, -0.095] | -0.140 [-0.346, +0.066] | 0.447 | 322 | 1.500 [0.800, 1.500] | 0.991 | 0.733 | 0.000 | 0.000 | 0.000 | 0.431 / 0.387 | 0.700 | 0.783 | 0.000 |
| lora_actreg | nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0003 | 20 | 0.412 (0.132) | -0.171 [-0.233, -0.109] | -0.171 [-0.377, +0.036] | 0.412 | 297 | 1.500 [0.833, 1.500] | 1.000 | 0.741 | 0.000 | 0.000 | 0.000 | 0.390 / 0.373 | 0.642 | 0.733 | 0.000 |
| edit_transferred | nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 20 | 0.661 (0.011) | +0.078 [+0.072, +0.083] | +0.078 [-0.018, +0.174] | 0.828 | 596 | 1.000 [0.500, 1.500] | 0.799 | 0.638 | 0.971 | 0.971 | 0.761 | 0.730 / 0.680 | 0.800 | 0.667 | 0.600 |
| supp.edit_transferred_sham | nx__sc2_3b__F1@L25__syn__sham__sel__lam10__lr0.0001 | 20 | 0.608 (0.035) | +0.025 [+0.009, +0.041] | +0.025 [-0.055, +0.105] | 0.760 | 547 | 1.500 [0.500, 1.500] | 0.801 | 0.658 | 0.972 | 0.972 | 0.762 | 0.730 / 0.672 | 0.650 | 0.613 | 0.587 |

## granite3b (round 1, tree `runs_confirm`, 36 test tasks, seeds 500-519)

| condition | arm | runs | joint-win (sd) | delta vs prompt, runs [95% CI] | delta, tasks [95% CI] | pass | n passing | median red [IQR] | share>0 | share>=1 | same neutral | same neutral no-ws | same directive | diff_sim neu / dir | easy | medium | hard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | cfA base | 1 | 0.694 (--) | -- | -- | 0.722 | 26 | 2.267 [1.638, 2.729] | 0.962 | 0.885 | -- | -- | -- | 0.998 / 0.664 | 0.500 | 0.667 | 0.800 |
| edit_plain | nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0003 | 20 | 0.440 (0.058) | -0.254 [-0.281, -0.227] | -0.254 [-0.507, -0.001] | 0.440 | 317 | 1.500 [0.667, 1.500] | 1.000 | 0.722 | 0.000 | 0.000 | 0.000 | 0.461 / 0.416 | 0.733 | 0.763 | 0.000 |
| edit_actreg | nx__granite3b__F1@L15__syn__probe__sel__lam3__lr0.0001 | 20 | 0.774 (0.021) | +0.079 [+0.069, +0.089] | +0.079 [-0.039, +0.197] | 0.801 | 577 | 2.125 [1.500, 2.667] | 0.965 | 0.827 | 0.969 | 0.969 | 0.435 | 0.995 / 0.655 | 0.833 | 0.747 | 0.777 |
| edit_sham | nx__granite3b__F1@L15__syn__sham__sel__lam3__lr0.0001 | 20 | 0.619 (0.082) | -0.075 [-0.113, -0.037] | -0.075 [-0.181, +0.031] | 0.664 | 478 | 2.200 [1.667, 2.750] | 0.933 | 0.843 | 0.932 | 0.932 | 0.347 | 0.982 / 0.651 | 0.308 | 0.657 | 0.707 |
| lora_plain | nx__granite3b__F2@all__syn__task__nogate__lam0__lr0.0001 | 20 | 0.525 (0.048) | -0.169 [-0.192, -0.147] | -0.169 [-0.421, +0.083] | 0.525 | 378 | 1.500 [0.667, 1.500] | 1.000 | 0.698 | 0.000 | 0.000 | 0.000 | 0.487 / 0.419 | 0.950 | 0.880 | 0.000 |
| lora_actreg | nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0003 | 20 | 0.372 (0.098) | -0.322 [-0.368, -0.276] | -0.322 [-0.540, -0.104] | 0.372 | 268 | 1.500 [1.500, 1.500] | 1.000 | 0.772 | 0.000 | 0.000 | 0.000 | 0.459 / 0.372 | 0.508 | 0.690 | 0.000 |
| edit_transferred | nx__granite3b__F1@L15__syn__probe__sel__lam10__lr0.0001 | 20 | 0.697 (0.012) | +0.003 [-0.003, +0.009] | +0.003 [-0.135, +0.141] | 0.751 | 541 | 2.000 [1.167, 2.667] | 0.928 | 0.780 | 0.972 | 0.972 | 0.424 | 0.996 / 0.665 | 0.833 | 0.670 | 0.670 |

## qwen7b (round 1, tree `runs_confirm`, 36 test tasks, seeds 500-519)

| condition | arm | runs | joint-win (sd) | delta vs prompt, runs [95% CI] | delta, tasks [95% CI] | pass | n passing | median red [IQR] | share>0 | share>=1 | same neutral | same neutral no-ws | same directive | diff_sim neu / dir | easy | medium | hard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | cfA base | 1 | 0.583 (--) | -- | -- | 0.583 | 21 | 1.500 [1.500, 1.500] | 1.000 | 0.810 | -- | -- | -- | 0.602 / 0.317 | 0.667 | 0.933 | 0.200 |
| edit_plain | nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.0001 | 20 | 0.540 (0.017) | -0.043 [-0.051, -0.035] | -0.043 [-0.196, +0.109] | 0.540 | 389 | 1.333 [0.667, 1.500] | 1.000 | 0.692 | 0.000 | 0.000 | 0.000 | 0.538 / 0.338 | 1.000 | 0.897 | 0.000 |
| edit_actreg | nx__qwen7b__F1@L25__syn__probe__sel__lam10__lr0.0001 | 20 | 0.586 (0.030) | +0.003 [-0.011, +0.017] | +0.003 [-0.086, +0.091] | 0.590 | 425 | 1.500 [1.333, 1.500] | 0.993 | 0.779 | 0.292 | 0.292 | 0.443 | 0.641 / 0.308 | 0.758 | 0.903 | 0.200 |
| edit_sham | nx__qwen7b__F1@L25__syn__sham__sel__lam10__lr0.0001 | 20 | 0.576 (0.015) | -0.007 [-0.014, +0.000] | -0.007 [-0.047, +0.033] | 0.579 | 417 | 1.500 [1.333, 1.500] | 0.995 | 0.806 | 0.614 | 0.614 | 0.807 | 0.634 / 0.317 | 0.658 | 0.920 | 0.200 |
| lora_plain | nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0001 | 20 | 0.544 (0.047) | -0.039 [-0.061, -0.017] | -0.039 [-0.180, +0.102] | 0.544 | 392 | 1.500 [0.667, 1.500] | 1.000 | 0.719 | 0.000 | 0.000 | 0.000 | 0.317 / 0.339 | 0.917 | 0.940 | 0.000 |
| lora_actreg | nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0001 | 20 | 0.538 (0.095) | -0.046 [-0.090, -0.002] | -0.046 [-0.182, +0.091] | 0.538 | 387 | 1.500 [0.667, 1.500] | 1.000 | 0.716 | 0.000 | 0.000 | 0.000 | 0.605 / 0.343 | 0.917 | 0.923 | 0.000 |
| supp.edit3_actreg | nx__qwen7b__F1@L13.19.25__syn__probe__sel__lam1__lr0.0001 | 20 | 0.544 (0.019) | -0.039 [-0.048, -0.030] | -0.039 [-0.191, +0.113] | 0.544 | 392 | 1.500 [0.667, 1.500] | 1.000 | 0.694 | 0.000 | 0.000 | 0.000 | 0.533 / 0.346 | 1.000 | 0.907 | 0.000 |
| supp.edit3_sham | nx__qwen7b__F1@L13.19.25__syn__sham__sel__lam1__lr0.0001 | 20 | 0.583 (0.022) | +0.000 [-0.010, +0.010] | +0.000 [-0.135, +0.135] | 0.583 | 420 | 1.500 [0.667, 1.500] | 1.000 | 0.714 | 0.003 | 0.003 | 0.000 | 0.526 / 0.341 | 1.000 | 0.963 | 0.037 |

## qwen7b@2 (round 2, tree `runs_confirm2`, 36 test tasks, seeds 600-619)

| condition | arm | runs | joint-win (sd) | delta vs prompt, runs [95% CI] | delta, tasks [95% CI] | pass | n passing | median red [IQR] | share>0 | share>=1 | same neutral | same neutral no-ws | same directive | diff_sim neu / dir | easy | medium | hard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | cfA base | 1 | 0.583 (--) | -- | -- | 0.583 | 21 | 1.500 [1.500, 1.500] | 1.000 | 0.810 | -- | -- | -- | 0.602 / 0.317 | 0.667 | 0.933 | 0.200 |
| edit_plain | nx__qwen7b__F1@L6__syn__task__nogate__lam0__lr0.0003 | 20 | 0.593 (0.014) | +0.010 [+0.003, +0.016] | +0.010 [-0.125, +0.144] | 0.594 | 428 | 1.500 [0.667, 1.500] | 0.998 | 0.727 | 0.000 | 0.000 | 0.000 | 0.457 / 0.322 | 0.992 | 1.000 | 0.027 |
| edit_actreg | nx__qwen7b__F1@L13.19.25__syn__probe__sel__lam1__lr0.0001 | 20 | 0.538 (0.019) | -0.046 [-0.055, -0.037] | -0.046 [-0.199, +0.108] | 0.538 | 387 | 1.500 [0.667, 1.500] | 1.000 | 0.690 | 0.000 | 0.000 | 0.000 | 0.535 / 0.343 | 1.000 | 0.890 | 0.000 |
| edit_sham | nx__qwen7b__F1@L13.19.25__syn__sham__sel__lam1__lr0.0001 | 20 | 0.579 (0.029) | -0.004 [-0.018, +0.009] | -0.004 [-0.140, +0.131] | 0.579 | 417 | 1.500 [0.667, 1.500] | 1.000 | 0.712 | 0.004 | 0.004 | 0.000 | 0.526 / 0.342 | 1.000 | 0.960 | 0.030 |
| lora_plain | nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003 | 20 | 0.567 (0.051) | -0.017 [-0.041, +0.007] | -0.017 [-0.155, +0.121] | 0.568 | 409 | 1.500 [0.667, 1.500] | 0.998 | 0.726 | 0.000 | 0.000 | 0.000 | 0.380 / 0.354 | 0.925 | 0.960 | 0.030 |
