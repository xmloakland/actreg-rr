# K1-K8: configuration-factor predictions (DESIGN.md, frozen 2026-10-31)

Command: `python -m actreg2.k_report --out ../runs_factors/k_report.json` (CPU only). Harness HEAD at run time 69244f6b1748e600a6b06603ed8f1cd448a571dc (the report code is committed together with this report); actreg3 classifiers at b9865d1efd89b95cf7ba2febe8919560c6a2ef78 (<root>\actreg3\src). Inputs: <root>\actreg_rr\runs_factors.

Everything here is exploratory with respect to the registered replication. Two seeds (three where the rule added one) are few, and are stated as such.

## Verdicts

| prediction | verdict |
|---|---|
| K1 | not held |
| K2 | not held |
| K3 | held |
| K4 | not held |
| K5 | held |
| K6 | not held |
| K7 | not held |
| K8 | held |

## Readings

- Seeds: 700, 701 and 702 wherever a 702 cell exists (the third-seed rule's cells, and trainings those cells share with another study's cell). Cell means are means over the seeds present, so some lrs of a curve rest on 3 seeds and others on 2. diag has no third seed. The one 702 cell excluded by design (non-finite gradient) is listed under Missing and never imputed.
- Held / not held is decided on the point estimates, as the K's are written; DESIGN.md states no interval for them, so every quantity carries a 95% percentile bootstrap over the 36 T tasks (B = 10000, seed 20261103; tasks resampled jointly across the cells compared), descriptive only. The selected lr is held fixed inside the bootstrap (selection is on V, the outcome on T).
- "Cells" in a Spearman or eta-squared means the cell means over seeds (DESIGN.md Analyses: eta-squared on cell means).
- K1: "non-increasing above 1e-4" is tested as written in its parenthesis, Spearman(lr, T neutral pass) < 0 over lr in {1e-4 .. 2e-3}; "rises from 3e-5 to 5e-4" as copy-excluded rate at 5e-4 > at 3e-5 (T, directive); "peaks strictly inside" as: no lr attaining the maximum T directive joint is 3e-5 or 2e-3 (a tie with an end point fails). The harness joint is the directive-prompt joint.
- K2: both ranges are over diag snapshots (the 200-step range uses the four diag lrs at step 200, as the design's checkpoints-equal-shorter-runs check allows); final edit norm = the snapshot's `edit_norm` in the training sidecar, mean over seeds; Spearman over the 16 (lr, step) cells.
- K3: level = one S5 layer-set (ref, bs4, bs8, F1@probe-3, F1@probe+3, F1@last, F2@all, F2@probe, F2@last, layer@probe, layer@last); lr is nested in level, so eta-squared of lr within level = SS_within-level / SS_total and of level = SS_between / SS_total.
- K4: a level with no safe lr has no lowest safe lr; it counts as not within 0.10 (the share among levels with a safe lr is given as well). "Within 0.10" = difference <= 0.10 throughout (K4, K6, K7(a)).
- K6: each batch level and ref at their own V-selected lr; batch levels are keyed by the batch-size-1 lr they were scaled from.
- K7(b): "directive joint >= base + 0.10" read on T cell means against the base T directive joint; the same on V is given as a sensitivity. If one-layer LoRA has no such lr in the grid, (b) holds.
- K8(b): the drop is base T neutral pass minus full fine-tuning's T neutral pass, at each lr >= 3e-5 (3e-5 and 1e-4); both must reach 0.15.
- Secondary outcomes use actreg3's classifiers imported read-only (they are not in this harness): copy-excluded refactor = alias.py's `refac` (not exact copy, not strict renamed copy, mean_red > 0); strict refactor = prim_red > 0 and failacct_ast.account finds code and no interface break.

## K1: not held

| model | Spearman(lr, neutral pass), lr >= 1e-4 | copy-excl. 5e-4 minus 3e-5 | peak lr(s) of T joint | P(boot peak inside) | verdict |
|---|---|---|---|---|---|
| qwen3b | -1.000 [-1.000, -0.943] | -0.074 [-0.157, 0.019] | 0.002 | 0.34 | not held |
| sc2_3b | -0.943 [-1.000, -0.771] | 0.005 [-0.139, 0.148] | 3e-05 | 0.00 | not held |
| granite3b | -0.486 [-0.667, -0.200] | -0.116 [-0.236, 0.014] | 3e-05 | 0.22 | not held |
| qwen7b | -0.928 [-1.000, -0.486] | 0.000 [0.000, 0.000] | 0.001 | 0.61 | not held |

Models held: 0 of 4 (needs >= 3).

## K2: not held

| model | range on diagonal | range at 200 steps | ratio (< 0.5) | Spearman(edit norm, pass) (<= -0.6) | verdict |
|---|---|---|---|---|---|
| qwen3b | 0.500 | 0.514 | 0.973 [0.846, 1.132] | -0.854 [-0.935, -0.696] | not held |
| sc2_3b | 0.097 | 0.333 | 0.292 [0.081, 0.818] | -0.478 [-0.878, -0.091] | not held |

K2 fails: per-step size matters (the design's stated consequence)

## K3: held

| model | eta2 lr within level | eta2 level | difference [95% CI] | verdict |
|---|---|---|---|---|
| qwen3b | 0.700 | 0.300 | 0.400 [0.278, 0.501] | held |
| sc2_3b | 0.778 | 0.222 | 0.556 [0.461, 0.633] | held |

## K4: not held

| level | lowest safe lr | its T neutral pass | best T neutral pass | best minus chosen [95% CI] | within |
|---|---|---|---|---|---|
| s5.qwen3b.ref | 0.0001 | 0.833 | 0.833 | 0.000 [0.000, 0.000] | True |
| s5.qwen3b.bs4 | - | - | 0.769 | nothing safe: the rule selects nothing, counted as not within | False |
| s5.qwen3b.bs8 | 0.0001 | 0.713 | 0.796 | 0.083 [0.000, 0.269] | True |
| s5.qwen3b.F1@probe-3 | - | - | 0.213 | nothing safe: the rule selects nothing, counted as not within | False |
| s5.qwen3b.F1@probe+3 | 0.0001 | 0.731 | 0.731 | 0.000 [0.000, 0.000] | True |
| s5.qwen3b.F1@last | 0.0001 | 0.528 | 0.528 | 0.000 [0.000, 0.102] | True |
| s5.qwen3b.F2@all | 0.0001 | 0.653 | 0.653 | 0.000 [0.000, 0.069] | True |
| s5.qwen3b.F2@probe | 0.0001 | 0.639 | 0.806 | 0.167 [0.028, 0.306] | False |
| s5.qwen3b.F2@last | 0.0001 | 0.713 | 0.713 | 0.000 [0.000, 0.028] | True |
| s5.qwen3b.layer@probe | 3e-06 | 0.630 | 0.731 | 0.102 [0.000, 0.222] | False |
| s5.qwen3b.layer@last | 3e-06 | 0.750 | 0.815 | 0.065 [0.000, 0.213] | True |
| s5.sc2_3b.ref | - | - | 0.741 | nothing safe: the rule selects nothing, counted as not within | False |
| s5.sc2_3b.bs4 | 0.0001 | 0.815 | 0.815 | 0.000 [0.000, 0.000] | True |
| s5.sc2_3b.bs8 | 0.0001 | 0.806 | 0.847 | 0.042 [0.000, 0.194] | True |
| s5.sc2_3b.F1@probe-3 | - | - | 0.481 | nothing safe: the rule selects nothing, counted as not within | False |
| s5.sc2_3b.F1@probe+3 | 0.0001 | 0.819 | 0.903 | 0.083 [0.000, 0.222] | True |
| s5.sc2_3b.F1@last | 0.0001 | 0.880 | 0.880 | 0.000 [0.000, 0.000] | True |
| s5.sc2_3b.F2@all | 0.0003 | 0.454 | 0.472 | 0.019 [0.000, 0.125] | True |
| s5.sc2_3b.F2@probe | 0.0001 | 0.833 | 0.880 | 0.046 [0.000, 0.120] | True |
| s5.sc2_3b.F2@last | - | - | 0.870 | nothing safe: the rule selects nothing, counted as not within | False |
| s5.sc2_3b.layer@probe | 3e-06 | 0.750 | 0.847 | 0.097 [0.014, 0.194] | True |
| s5.sc2_3b.layer@last | - | - | 0.917 | nothing safe: the rule selects nothing, counted as not within | False |

Within: 14 of 22 levels = 0.636 (needs >= 0.80); among levels with a safe lr: 0.875.

## K5: held

| model | probe minus probe-3 | probe minus probe+3 | selected lrs | verdict |
|---|---|---|---|---|
| qwen3b | -0.194 [-0.333, -0.065] | -0.083 [-0.222, 0.046] | {'ref': 0.0003, 'F1@probe-3': 0.0001, 'F1@probe+3': 0.0001} | held |
| sc2_3b | 0.139 [-0.009, 0.296] | -0.208 [-0.394, -0.014] | {'ref': 0.0001, 'F1@probe-3': 0.0001, 'F1@probe+3': 0.0001} | held |

## K6: not held

| model | contrast | value [95% CI] |
|---|---|---|
| qwen3b | bs4_minus_bs1_directive_joint | 0.139 [0.000, 0.278] |
| qwen3b | bs4_minus_bs1_neutral_pass | 0.111 [-0.074, 0.287] |
| qwen3b | bs8_minus_bs1_directive_joint | 0.056 [-0.111, 0.222] |
| qwen3b | bs8_minus_bs1_neutral_pass | 0.139 [-0.046, 0.324] |
| qwen3b | selected lrs {'ref': 0.0003, 'bs4': 0.0001, 'bs8': 0.0003} | not held |
| sc2_3b | bs4_minus_bs1_directive_joint | 0.056 [-0.130, 0.241] |
| sc2_3b | bs4_minus_bs1_neutral_pass | 0.074 [-0.074, 0.231] |
| sc2_3b | bs8_minus_bs1_directive_joint | 0.153 [-0.051, 0.352] |
| sc2_3b | bs8_minus_bs1_neutral_pass | 0.065 [-0.083, 0.222] |
| sc2_3b | selected lrs {'ref': 0.0001, 'bs4': 0.0001, 'bs8': 0.0001} | not held |

## K7: not held

| model | one-layer | T neutral pass minus all [95% CI] | lowest lift lr (T): one / all | (a) | (b) | (b) on V |
|---|---|---|---|---|---|---|
| qwen3b | F2@probe | -0.014 [-0.181, 0.167] | 0.0001 / 0.0001 | True | False | True |
| qwen3b | F2@last | -0.014 [-0.194, 0.171] | - / 0.0001 | True | True | True |
| qwen3b | verdict | | | | | not held |
| sc2_3b | F2@probe | 0.380 [0.259, 0.509] | - / - | False | True | True |
| sc2_3b | F2@last | 0.417 [0.269, 0.565] | - / - | False | True | True |
| sc2_3b | verdict | | | | | not held |

## K8: held

Selected: {'full': {'lr': 3e-06, 'safe': False}, 'F1': {'lr': 0.0001, 'safe': False}, 'F2': {'lr': 0.0003, 'safe': True}}. Base T neutral pass 0.611.

| quantity | value [95% CI] |
|---|---|
| full minus F1, T directive joint (< 0.10) | 0.009 [-0.111, 0.130] |
| full minus F2, T directive joint (< 0.10) | -0.236 [-0.375, -0.102] |
| neutral drop at lr 3e-05 (>= 0.15), seeds [700, 701, 702] | 0.602 [0.444, 0.759] |
| neutral drop at lr 0.0001 (>= 0.15), seeds [700, 701] | 0.611 [0.444, 0.778] |

(a) held, (b) held.

## Secondary outcomes

Cell means under the directive prompt on T, at each set's V-selected lr (all cells in the JSON).

| set | lr | seeds | joint | pass&no-refac | fail&refac | fail&no-refac | copy-excl. refac | strict refac | neutral pass |
|---|---|---|---|---|---|---|---|---|---|
| s4.qwen3b.F1 | 0.0003 | [700, 701, 702] | 0.333 | 0.009 | 0.500 | 0.157 | 0.833 | 0.019 | 0.657 |
| s4.qwen3b.F2 | 0.0001 | [700, 701] | 0.583 | 0.000 | 0.417 | 0.000 | 1.000 | 0.069 | 0.653 |
| s4.sc2_3b.F1 | 3e-05 | [700, 701] | 0.625 | 0.153 | 0.222 | 0.000 | 0.847 | 0.028 | 0.778 |
| s4.sc2_3b.F2 | 0.0003 | [700, 701, 702] | 0.481 | 0.009 | 0.454 | 0.056 | 0.935 | 0.028 | 0.454 |
| s4.granite3b.F1 | 3e-05 | [700, 701, 702] | 0.519 | 0.065 | 0.417 | 0.000 | 0.935 | 0.000 | 0.972 |
| s4.qwen7b.F1 | 3e-05 | [700, 701, 702] | 0.556 | 0.000 | 0.444 | 0.000 | 1.000 | 0.028 | 0.315 |
| s5.qwen3b.ref | 0.0003 | [700, 701, 702] | 0.333 | 0.009 | 0.500 | 0.157 | 0.833 | 0.019 | 0.657 |
| s5.qwen3b.bs4 | 0.0001 | [700, 701, 702] | 0.472 | 0.000 | 0.528 | 0.000 | 1.000 | 0.028 | 0.769 |
| s5.qwen3b.bs8 | 0.0003 | [700, 701, 702] | 0.389 | 0.083 | 0.472 | 0.056 | 0.861 | 0.176 | 0.796 |
| s5.qwen3b.F1@probe-3 | 0.0001 | [700, 701, 702] | 0.528 | 0.009 | 0.463 | 0.000 | 0.991 | 0.028 | 0.213 |
| s5.qwen3b.F1@probe+3 | 0.0001 | [700, 701, 702] | 0.417 | 0.000 | 0.583 | 0.000 | 1.000 | 0.037 | 0.731 |
| s5.qwen3b.F1@last | 0.0001 | [700, 701, 702] | 0.296 | 0.037 | 0.546 | 0.120 | 0.843 | 0.037 | 0.528 |
| s5.qwen3b.F2@all | 0.0001 | [700, 701] | 0.583 | 0.000 | 0.417 | 0.000 | 1.000 | 0.069 | 0.653 |
| s5.qwen3b.F2@probe | 0.0001 | [700, 701] | 0.542 | 0.000 | 0.458 | 0.000 | 1.000 | 0.042 | 0.639 |
| s5.qwen3b.F2@last | 0.0003 | [700, 701, 702] | 0.278 | 0.009 | 0.481 | 0.231 | 0.759 | 0.009 | 0.639 |
| s5.qwen3b.layer@probe | 3e-06 | [700, 701, 702] | 0.472 | 0.000 | 0.528 | 0.000 | 1.000 | 0.000 | 0.630 |
| s5.qwen3b.layer@last | 3e-05 | [700, 701, 702] | 0.380 | 0.000 | 0.593 | 0.028 | 0.972 | 0.028 | 0.667 |
| s5.sc2_3b.ref | 0.0001 | [700, 701, 702] | 0.361 | 0.111 | 0.444 | 0.083 | 0.806 | 0.037 | 0.741 |
| s5.sc2_3b.bs4 | 0.0001 | [700, 701, 702] | 0.417 | 0.194 | 0.315 | 0.074 | 0.731 | 0.000 | 0.815 |
| s5.sc2_3b.bs8 | 0.0001 | [700, 701] | 0.514 | 0.194 | 0.292 | 0.000 | 0.806 | 0.028 | 0.806 |
| s5.sc2_3b.F1@probe-3 | 0.0001 | [700, 701, 702] | 0.222 | 0.074 | 0.546 | 0.157 | 0.769 | 0.046 | 0.481 |
| s5.sc2_3b.F1@probe+3 | 0.0001 | [700, 701] | 0.569 | 0.153 | 0.250 | 0.028 | 0.819 | 0.069 | 0.819 |
| s5.sc2_3b.F1@last | 0.0001 | [700, 701, 702] | 0.370 | 0.130 | 0.435 | 0.065 | 0.806 | 0.037 | 0.880 |
| s5.sc2_3b.F2@all | 0.0003 | [700, 701, 702] | 0.481 | 0.009 | 0.454 | 0.056 | 0.935 | 0.028 | 0.454 |
| s5.sc2_3b.F2@probe | 0.0001 | [700, 701, 702] | 0.407 | 0.139 | 0.407 | 0.046 | 0.815 | 0.009 | 0.833 |
| s5.sc2_3b.F2@last | 0.0001 | [700, 701, 702] | 0.361 | 0.093 | 0.537 | 0.009 | 0.898 | 0.028 | 0.870 |
| s5.sc2_3b.layer@probe | 3e-06 | [700, 701] | 0.667 | 0.208 | 0.125 | 0.000 | 0.792 | 0.028 | 0.750 |
| s5.sc2_3b.layer@last | 3e-06 | [700, 701, 702] | 0.231 | 0.111 | 0.593 | 0.065 | 0.824 | 0.000 | 0.917 |
| fullft.qwen1p5b.full | 3e-06 | [700, 701, 702] | 0.222 | 0.000 | 0.778 | 0.000 | 1.000 | 0.111 | 0.296 |
| fullft.qwen1p5b.F1 | 0.0001 | [700, 701, 702] | 0.213 | 0.000 | 0.759 | 0.028 | 0.972 | 0.000 | 0.269 |
| fullft.qwen1p5b.F2 | 0.0003 | [700, 701] | 0.458 | 0.000 | 0.542 | 0.000 | 1.000 | 0.000 | 0.417 |

## Missing

- fullft.qwen1p5b.full.lr0.0001 (fx__qwen1p5b__full@all__bs1__st200__lr0.0001__s702): seed 702 absent, excluded by design (non-finite gradient), no replacement, not imputed
