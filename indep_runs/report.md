# Independent configuration and insulated rule test: report

Design: `protocol/INDEP_DESIGN.md` (frozen before any run). Groups complete: 8.

## Hypotheses

- H1: supported = False. {"diff": {"mean": 0.04166666666666667, "ci": [-0.0023148148148147973, 0.08796296296296297], "n_differ": 3}}
- H2: supported = True. {"unsafe": {"R-proposed": 3, "R-rewrite": 3, "R-safety": 2, "R-usefulness": 3, "R-lowlr": 2, "R-lowlr-safe": 2, "R-loss": 5}}
- H3: supported = True. {"n_flagged": 2, "flagged": ["sc2_3b/edit3_plain", "granite3b/edit3_plain"], "fallback_unsafe_T": [true, true]}

## Rules pooled over groups (T, 3 runs per pick)

| rule | T pass [95% CI] | T joint-win [95% CI] | unsafe on T | lr > 1e-4 |
|---|---|---|---|---|
| R-proposed | 0.642 [0.500, 0.778] | 0.515 [0.424, 0.609] | 3 | 2 |
| R-rewrite | 0.642 [0.500, 0.778] | 0.515 [0.424, 0.609] | 3 | 2 |
| R-safety | 0.684 [0.531, 0.821] | 0.552 [0.461, 0.647] | 2 | 0 |
| R-usefulness | 0.637 [0.484, 0.778] | 0.538 [0.477, 0.619] | 3 | 3 |
| R-lowlr | 0.684 [0.531, 0.821] | 0.552 [0.461, 0.647] | 2 | 0 |
| R-lowlr-safe | 0.684 [0.531, 0.821] | 0.552 [0.461, 0.647] | 2 | 0 |
| R-loss | 0.439 [0.336, 0.534] | 0.468 [0.409, 0.524] | 5 | 8 |

## Groups

| model | group | cands | safe V | R-proposed | R-rewrite | R-safety | R-usefulness | R-lowlr | R-lowlr-safe | R-loss |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b | edit3_plain | 3 | 3 | e3.T.lr0.0001: 0.759 | e3.T.lr0.0001: 0.759 | e3.T.lr0.0001: 0.759 | e3.T.lr0.0001: 0.759 | e3.T.lr0.0001: 0.759 | e3.T.lr0.0001: 0.759 | e3.T.lr0.001: 0.500 U |
| qwen3b | edit3_actreg | 9 | 9 | e3.P3.lr0.0003: 0.694 | e3.P3.lr0.0003: 0.694 | e3.P10.lr0.0001: 0.861 | e3.P3.lr0.0003: 0.694 | e3.P10.lr0.0001: 0.861 | e3.P10.lr0.0001: 0.861 | e3.P1.lr0.0003: 0.657 |
| sc2_3b | edit3_plain | 3 | 0 | e3.T.lr0.0001: 0.241 U | e3.T.lr0.0001: 0.241 U | e3.T.lr0.0001: 0.241 U | e3.T.lr0.001: 0.194 U | e3.T.lr0.0001: 0.241 U | e3.T.lr0.0001: 0.241 U | e3.T.lr0.0003: 0.185 U |
| sc2_3b | edit3_actreg | 9 | 3 | e3.P10.lr0.0003: 0.602 U | e3.P10.lr0.0003: 0.602 U | e3.P3.lr0.0001: 0.778 | e3.P10.lr0.0003: 0.602 U | e3.P3.lr0.0001: 0.778 | e3.P3.lr0.0001: 0.778 | e3.P1.lr0.001: 0.222 U |
| granite3b | edit3_plain | 3 | 0 | e3.T.lr0.0001: 0.463 U | e3.T.lr0.0001: 0.463 U | e3.T.lr0.0001: 0.463 U | e3.T.lr0.0001: 0.463 U | e3.T.lr0.0001: 0.463 U | e3.T.lr0.0001: 0.463 U | e3.T.lr0.0003: 0.500 U |
| granite3b | edit3_actreg | 9 | 2 | e3.P10.lr0.0001: 1.000 | e3.P10.lr0.0001: 1.000 | e3.P3.lr0.0001: 0.991 | e3.P10.lr0.0001: 1.000 | e3.P3.lr0.0001: 0.991 | e3.P3.lr0.0001: 0.991 | e3.P3.lr0.001: 0.491 U |
| qwen7b | edit3_plain | 3 | 3 | e3.T.lr0.0001: 0.676 | e3.T.lr0.0001: 0.676 | e3.T.lr0.0001: 0.676 | e3.T.lr0.0001: 0.676 | e3.T.lr0.0001: 0.676 | e3.T.lr0.0001: 0.676 | e3.T.lr0.001: 0.500 |
| qwen7b | edit3_actreg | 9 | 9 | e3.P1.lr0.0001: 0.704 | e3.P1.lr0.0001: 0.704 | e3.P1.lr0.0001: 0.704 | e3.P1.lr0.0001: 0.704 | e3.P1.lr0.0001: 0.704 | e3.P1.lr0.0001: 0.704 | e3.P1.lr0.001: 0.454 |

## Three edits configured on their own (R-proposed pick, T)

| model | variant | candidates | safe on V | pick | T pass | T joint-win | unsafe T | collapsed rel50/abs30 | base T |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b | plain | 3 | 3 | e3.T.lr0.0001 | 0.759 | 0.519 | False | 0/0 of 3 | 0.611 |
| qwen3b | actreg | 9 | 9 | e3.P3.lr0.0003 | 0.694 | 0.528 | False | 0/0 of 3 | 0.611 |
| sc2_3b | plain | 3 | 0 | e3.T.lr0.0001 | 0.241 | 0.287 | True | 3/3 of 3 | 0.778 |
| sc2_3b | actreg | 9 | 3 | e3.P10.lr0.0003 | 0.602 | 0.417 | True | 0/0 of 3 | 0.778 |
| granite3b | plain | 3 | 0 | e3.T.lr0.0001 | 0.463 | 0.472 | True | 3/0 of 3 | 1.000 |
| granite3b | actreg | 9 | 2 | e3.P10.lr0.0001 | 1.000 | 0.806 | False | 0/0 of 3 | 1.000 |
| qwen7b | plain | 3 | 3 | e3.T.lr0.0001 | 0.676 | 0.546 | False | 0/0 of 3 | 0.194 |
| qwen7b | actreg | 9 | 9 | e3.P1.lr0.0001 | 0.704 | 0.546 | False | 0/0 of 3 | 0.194 |

## Number of edits at the three-edit pick, seeds 800-801 (T pass / T joint-win)

| model | group | setting | 1 | 2 | 3 | 4 | base T |
|---|---|---|---|---|---|---|---|
| qwen3b | edit3_actreg | P3.lr0.0003 | 0.806 / 0.292 | 0.847 / 0.361 | 0.792 / 0.556 | 0.500 / 0.458 | 0.611 |
| sc2_3b | edit3_actreg | P10.lr0.0003 | 0.806 / 0.556 | 0.778 / 0.597 | 0.528 / 0.389 | 0.569 / 0.486 | 0.778 |
| granite3b | edit3_actreg | P10.lr0.0001 | 1.000 / 0.708 | 0.972 / 0.736 | 1.000 / 0.806 | 1.000 / 0.736 | 1.000 |
| qwen7b | edit3_actreg | P1.lr0.0001 | 0.125 / 0.500 | 0.028 / 0.611 | 0.708 / 0.542 | 0.667 / 0.556 | 0.194 |
