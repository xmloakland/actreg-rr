# G3 rank study: completion report (fail action applied in full)

Addendum: runs_gap/rank/ADDENDUM_completion.md (tag rank-completion-v1). K's r8 cells are not read; the rerun r8 cells are in every contrast. Gate: {'passed': False, 'r8_passed': True, 'base_passed': False}. Order check: True.

| prediction | earlier report | completion |
|---|---|---|
| R2 | not resolved | not resolved |
| R3 | not resolved | not resolved |
| R4 | not resolved | not resolved |
| R5 | not resolved | held |

Combined verdicts changed: ['R5']. Contrast verdicts changed: ['R5(b) Spearman(edit norm, T neutral pass), qwen3b cells'].

| contrast | level | earlier: value [interval] | verdict | completion: value [interval] | verdict |
|---|---|---|---|---|---|
| R2 qwen3b.r4 - base | 0.95 | +0.259 [+0.074, +0.444] | held | +0.259 [+0.074, +0.444] | held |
| R2 qwen3b.r8 - base | 0.95 | +0.120 [-0.167, +0.370] | not resolved | +0.120 [-0.167, +0.370] | not resolved |
| R2 qwen3b.r16 - base | 0.95 | -0.065 [-0.407, +0.232] | not resolved | -0.065 [-0.407, +0.232] | not resolved |
| R2 qwen3b.r32 - base | 0.95 | -0.102 [-0.361, +0.157] | not resolved | -0.102 [-0.361, +0.157] | not resolved |
| R2 qwen3b.r32a32 - base | 0.95 | +0.037 [-0.231, +0.278] | not resolved | +0.037 [-0.231, +0.278] | not resolved |
| R2 sc2_3b.r4 - base | 0.95 | -0.296 [-0.454, -0.139] | not held | -0.296 [-0.454, -0.139] | not held |
| R2 sc2_3b.r8 - base | 0.95 | -0.324 [-0.556, -0.074] | not resolved | -0.324 [-0.556, -0.074] | not resolved |
| R2 sc2_3b.r16 - base | 0.95 | -0.296 [-0.472, -0.130] | not held | -0.296 [-0.472, -0.130] | not held |
| R2 sc2_3b.r32 - base | 0.95 | -0.583 [-0.833, -0.278] | not held | -0.583 [-0.833, -0.278] | not held |
| R3 qwen3b r4 - r8 | 0.9 | +0.139 [-0.028, +0.343] | held | +0.139 [-0.028, +0.343] | held |
| R3 qwen3b r16 - r8 | 0.9 | -0.185 [-0.500, +0.120] | not resolved | -0.185 [-0.500, +0.120] | not resolved |
| R3 qwen3b r32 - r8 | 0.9 | -0.222 [-0.463, +0.019] | not resolved | -0.222 [-0.463, +0.019] | not resolved |
| R3 sc2_3b r4 - r8 | 0.9 | +0.028 [-0.157, +0.213] | not resolved | +0.028 [-0.157, +0.213] | not resolved |
| R3 sc2_3b r16 - r8 | 0.9 | +0.028 [-0.139, +0.194] | not resolved | +0.028 [-0.139, +0.194] | not resolved |
| R3 sc2_3b r32 - r8 | 0.9 | -0.259 [-0.574, +0.028] | not resolved | -0.259 [-0.574, +0.028] | not resolved |
| R4 qwen3b r4 - r8 | 0.9 | -0.083 [-0.213, +0.028] | not resolved | -0.083 [-0.213, +0.028] | not resolved |
| R4 qwen3b r16 - r8 | 0.9 | -0.046 [-0.167, +0.046] | not resolved | -0.046 [-0.167, +0.046] | not resolved |
| R4 qwen3b r32 - r8 | 0.9 | -0.139 [-0.380, +0.037] | not resolved | -0.139 [-0.380, +0.037] | not resolved |
| R4 sc2_3b r4 - r8 | 0.9 | +0.028 [-0.065, +0.130] | not resolved | +0.028 [-0.065, +0.130] | not resolved |
| R4 sc2_3b r16 - r8 | 0.9 | +0.000 [-0.083, +0.093] | held | +0.000 [-0.083, +0.093] | held |
| R4 sc2_3b r32 - r8 | 0.9 | -0.278 [-0.537, -0.028] | not resolved | -0.278 [-0.537, -0.028] | not resolved |
| R3 neighbour qwen3b@0.0003 r4 - r8 (exploratory) | 0.9 | +0.014 [-0.083, +0.056] | - | +0.000 [-0.083, +0.083] | - |
| R3 neighbour qwen3b@0.0003 r32 - r8 (exploratory) | 0.9 | -0.125 [-0.278, -0.028] | - | -0.056 [-0.250, +0.111] | - |
| scale arm neutral_pass step_size_r32scale2_minus_r32scale1 | 0.9 | -0.139 [-0.250, -0.028] | - | -0.139 [-0.250, -0.028] | - |
| scale arm neutral_pass rank_at_matched_update_r32scale1_minus_r8 | 0.9 | -0.083 [-0.315, +0.139] | - | -0.083 [-0.315, +0.139] | - |
| R1 neutral_pass rate_step_3e-4_minus_1e-4_mean_over_ranks_4.8.32 | 0.95 | -0.102 [-0.218, +0.014] | - | -0.106 [-0.241, +0.019] | - |
| R1 neutral_pass rank_step_r32_minus_r4_at_1e-4 | 0.95 | -0.361 [-0.556, -0.167] | - | -0.361 [-0.556, -0.167] | - |
| scale arm directive_joint step_size_r32scale2_minus_r32scale1 | 0.9 | -0.120 [-0.296, +0.037] | - | -0.120 [-0.296, +0.037] | - |
| scale arm directive_joint rank_at_matched_update_r32scale1_minus_r8 | 0.9 | -0.019 [-0.157, +0.111] | - | -0.019 [-0.157, +0.111] | - |
| R1 directive_joint rate_step_3e-4_minus_1e-4_mean_over_ranks_4.8.32 | 0.95 | +0.069 [-0.028, +0.125] | - | +0.037 [-0.028, +0.139] | - |
| R1 directive_joint rank_step_r32_minus_r4_at_1e-4 | 0.95 | -0.056 [-0.287, +0.130] | - | -0.056 [-0.287, +0.130] | - |
| R5(b) Spearman(edit norm, T neutral pass), qwen3b cells | 0.95 | - | not resolved | -0.659 [-0.922, -0.310] | held |

| cell | seeds | scale | T neutral pass | T directive joint | edit norm |
|---|---|---|---|---|---|
| qwen3b.r4.lr0.0001 | [700, 701, 702] | 2 | 0.870 | 0.472 | 3.64 |
| qwen3b.r8.lr0.0001 | [700, 701, 702] | 2 | 0.731 | 0.556 | 4.252 |
| qwen3b.r16.lr0.0001 | [700, 701, 702] | 2 | 0.546 | 0.509 | 4.901 |
| qwen3b.r32.lr0.0001 | [700, 701, 702] | 2 | 0.509 | 0.417 | 6.532 |
| qwen3b.r32a32.lr0.0001 | [700, 701, 702] | 1 | 0.648 | 0.537 | 3.476 |
| sc2_3b.r4.lr0.0003 | [700, 701, 702] | 2 | 0.481 | 0.509 | 5.86 |
| sc2_3b.r8.lr0.0003 | [700, 701, 702] | 2 | 0.454 | 0.481 | 7.303 |
| sc2_3b.r16.lr0.0003 | [700, 701, 702] | 2 | 0.481 | 0.481 | 9.337 |
| sc2_3b.r32.lr0.0003 | [700, 701, 702] | 2 | 0.194 | 0.204 | 25.5 |
| qwen3b.r4.lr0.0003 | [700, 701] | 2 | 0.569 | 0.583 | 6.98 |
| qwen3b.r8.lr0.0003 | [700, 701] | 2 | 0.569 | 0.458 | 9.368 |
| qwen3b.r32.lr0.0003 | [700, 701] | 2 | 0.514 | 0.500 | 21.48 |

K's stored r8 values beside the rerun ones (not in any contrast):

| training | K neutral pass | rerun | K directive joint | rerun | K edit norm | rerun | order same | loss max rel diff | neutral pass agree | directive joint agree |
|---|---|---|---|---|---|---|---|---|---|---|
| fx__qwen3b__F2@all__bs1__st200__lr0.0001__s700 | 0.500 | 0.500 | 0.556 | 0.556 | 4.387 | 4.387 | True | 0 | 36/36 | 36/36 |
| fx__qwen3b__F2@all__bs1__st200__lr0.0001__s701 | 0.806 | 0.806 | 0.611 | 0.611 | 4.292 | 4.292 | True | 0 | 36/36 | 36/36 |
| fx__qwen3b__F2@all__bs1__st200__lr0.0001__s702 | not a K cell (trained in this study) | | | | | | | | | |
| fx__sc2_3b__F2@all__bs1__st200__lr0.0003__s700 | 0.417 | 0.417 | 0.472 | 0.472 | 6.715 | 6.715 | True | 0 | 36/36 | 36/36 |
| fx__sc2_3b__F2@all__bs1__st200__lr0.0003__s701 | 0.667 | 0.667 | 0.556 | 0.556 | 7.053 | 7.053 | True | 0 | 36/36 | 36/36 |
| fx__sc2_3b__F2@all__bs1__st200__lr0.0003__s702 | 0.278 | 0.278 | 0.417 | 0.417 | 8.142 | 8.142 | True | 0 | 36/36 | 36/36 |
| fx__qwen3b__F2@all__bs1__st200__lr0.0003__s700 | 0.639 | 0.639 | 0.611 | 0.611 | 9.913 | 9.913 | True | 0 | 36/36 | 36/36 |
| fx__qwen3b__F2@all__bs1__st200__lr0.0003__s701 | 0.500 | 0.500 | 0.306 | 0.306 | 8.822 | 8.822 | True | 0 | 36/36 | 36/36 |

Manipulation checks: R5(a) {'old': None, 'new': True}; scale arm {'edit_norm_r32_scale1': 3.4758592050441224, 'edit_norm_r8': 4.252413450485814, 'within_25pct': True}.
Exploratory: the +-0.05 lines, the neighbour contrasts, R1, the scale arm and the secondary outcomes. sc2_3b's R3/R4 are read in an already-unsafe regime. Full intervals are in the JSON.
