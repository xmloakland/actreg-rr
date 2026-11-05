# K-A: audit of the frozen extractor quirk (empty extraction)

Generated 2026-11-05 00:02 by `python -X utf8 -m actreg2.gap_extract_report` (harness/); inputs: scan.json (`actreg2.gap_extract_audit`), the sandboxes and compare.json (`actreg2.gap_extract_bounds`). CPU only; the run trees were only read. The papers keep the frozen rule; this says how much it can matter.

## 1. What can and cannot be checked

Stored records keep only the EXTRACTED code (`gen` = `extract_code(text)`); the raw model text is not stored in any of the six run trees (records with raw text: 0 of 288324). A record hit by the quirk has `gen == ""`, so the empty-extraction count is an UPPER BOUND on the records the quirk hit; whether the raw text held a parseable class cannot be checked for any stored record without regenerating it (greedy decoding is deterministic on the same GPU stack; not done here, CPU only).

## 2. Counts (all stored records)

| study | records | empty extraction | share | parses, no class | short (<= 40 chars) |
|---|---|---|---|---|---|
| runs | 85800 | 985 | 1.15% | 67 | 100 |
| runs_confirm | 63768 | 221 | 0.35% | 24 | 138 |
| runs_confirm2 | 12012 | 60 | 0.50% | 96 | 64 |
| runs_s1b | 8640 | 20 | 0.23% | 0 | 12 |
| runs_factors | 66888 | 1145 | 1.71% | 132 | 66 |
| runs_next | 51216 | 1372 | 2.68% | 114 | 125 |
| **all** | 288324 | 3803 | 1.32% | 433 | 505 |

By model and prompt (empty / records):

| study | model | neutral | directive |
|---|---|---|---|
| runs | granite3b | 0 / 4818 | 0 / 3234 |
| runs | qwen3b | 675 / 44088 | 184 / 17556 |
| runs | qwen7b | 124 / 4818 | 2 / 3234 |
| runs | sc2_3b | 0 / 4818 | 0 / 3234 |
| runs_confirm | granite3b | 0 / 7896 | 0 / 7896 |
| runs_confirm | qwen3b | 86 / 6246 | 67 / 6246 |
| runs_confirm | qwen7b | 68 / 8856 | 0 / 8856 |
| runs_confirm | sc2_3b | 0 / 8886 | 0 / 8886 |
| runs_confirm2 | qwen7b | 50 / 6006 | 10 / 6006 |
| runs_factors | granite3b | 0 / 642 | 0 / 642 |
| runs_factors | qwen1p5b | 2 / 1926 | 0 / 1926 |
| runs_factors | qwen3b | 594 / 15396 | 518 / 15396 |
| runs_factors | qwen7b | 26 / 642 | 0 / 642 |
| runs_factors | sc2_3b | 5 / 14838 | 0 / 14838 |
| runs_next | granite3b | 0 / 2706 | 0 / 2706 |
| runs_next | qwen3b | 497 / 14850 | 820 / 14850 |
| runs_next | qwen7b | 53 / 4026 | 2 / 4026 |
| runs_next | sc2_3b | 0 / 4026 | 0 / 4026 |
| runs_s1b | granite3b | 0 / 1080 | 0 / 1080 |
| runs_s1b | qwen3b | 11 / 1080 | 1 / 1080 |
| runs_s1b | qwen7b | 7 / 972 | 1 / 972 |
| runs_s1b | sc2_3b | 0 / 1188 | 0 / 1188 |

Groups with the most empty extractions (approach = arm without seed and lr):

| study | model | approach | prompt | empty | records | share |
|---|---|---|---|---|---|---|
| runs_factors | qwen3b | fx__qwen3b__F1@L35__bs1__st200 | neutral | 189 | 594 | 0.318 |
| runs | qwen3b | qwen3b__F1__sham__sat__lam3 | neutral | 181 | 4356 | 0.042 |
| runs_factors | qwen3b | fx__qwen3b__F1@L35__bs1__st200 | directive | 158 | 594 | 0.266 |
| runs_next | qwen3b | nx__qwen3b__F1@L25__realfit__probe__sel__lam3 | directive | 156 | 396 | 0.394 |
| runs_factors | qwen3b | fx__qwen3b__F2@L35__bs1__st200 | neutral | 134 | 594 | 0.226 |
| runs | qwen3b | qwen3b__F1__task__nogate__lam0 | neutral | 128 | 4356 | 0.029 |
| runs_next | qwen3b | nx__qwen3b__F1@L25__real__probe__sel__lam3 | directive | 111 | 792 | 0.140 |
| runs_factors | qwen3b | fx__qwen3b__F2@L35__bs1__st200 | directive | 109 | 594 | 0.184 |
| runs_next | qwen3b | nx__qwen3b__F1@L35__syn__task__nogate__lam0 | directive | 95 | 396 | 0.240 |
| runs_next | qwen3b | nx__qwen3b__F1@L35__syn__task__nogate__lam0 | neutral | 95 | 396 | 0.240 |
| runs | qwen3b | qwen3b__F1__sham__sel__lam3 | neutral | 81 | 4356 | 0.019 |
| runs_next | qwen3b | nx__qwen3b__F2@all__real__probe__sel__lam0.3 | directive | 80 | 792 | 0.101 |
| runs | qwen7b | qwen7b__F1__task__nogate__lam0 | neutral | 77 | 1584 | 0.049 |
| runs_factors | qwen3b | fx__qwen3b__F2@L0.8.15__bs1__st200 | directive | 67 | 396 | 0.169 |
| runs_next | qwen3b | nx__qwen3b__F1@L15.20.25__syn__probe__sel__lam3 | neutral | 62 | 330 | 0.188 |
| runs_next | qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam3 | directive | 60 | 1518 | 0.040 |
| runs_next | qwen3b | nx__qwen3b__F1@L15.20.25__syn__probe__sel__lam3 | directive | 59 | 330 | 0.179 |
| runs_factors | qwen3b | fx__qwen3b__F2@L33-35__bs1__st200 | neutral | 57 | 264 | 0.216 |
| runs | qwen3b | qwen3b__F2__probe__sel__lam0.3 | directive | 54 | 3960 | 0.014 |
| runs | qwen3b | qwen3b__F1__probe__sel__lam3 | directive | 52 | 3960 | 0.013 |
| runs | qwen3b | qwen3b__F2__probe__sel__lam0.3 | neutral | 48 | 3960 | 0.012 |
| runs_next | qwen3b | nx__qwen3b__F2@all__syn__task__nogate__lam0 | directive | 48 | 1188 | 0.040 |
| runs_next | qwen3b | nx__qwen3b__F2@all__syn__task__nogate__lam0 | neutral | 47 | 1188 | 0.040 |
| runs_next | qwen3b | nx__qwen3b__F2@all__real__probe__sel__lam0.3 | neutral | 46 | 792 | 0.058 |
| runs_next | qwen3b | nx__qwen3b__F2@all__realfit__probe__sel__lam0.3 | directive | 45 | 396 | 0.114 |

## 3. Where the raw text exists (ClassEval smoke split, base Qwen-3B, 16 records)

The alternative extractor (`gap_extract_audit.alt_extract`: the frozen result if it has a class, else the first fenced block / pre-fence text / fence-stripped text from which the frozen extractor yields a class) changes 3 records, all with an empty frozen extraction; all 3 become scoreable; test pass changes in 0, joint-win in 0.

| id | prompt | frozen pass / joint | alternative pass / joint / mean_red |
|---|---|---|---|
| ce_nat_12 | neutral | False / False | False / False / 0.000 |
| ce_nat_12 | directive | False / False | False / False / 1.000 |
| ce_nat_24 | directive | False / False | False / False / 2.000 |

## 4. Bound on the headline numbers

Sandbox `frozen` (unchanged copy) reproduces every stored report: RESULTS True, CONFIRM True, CONFIRM2 True, effectiveness True, rule_compare True, k_report False. Sandbox `upper` counts every empty extraction as test pass and joint-win (3803 records). Each rate's true value under a better extractor lies between `frozen` and `upper` (or below `upper` if the recovered code fails, as all three smoke cases did).

| number | paper | frozen | upper bound | shift | changes at 2 dp |
|---|---|---|---|---|---|
| Qwen-3B plain edit, neutral pass (main study) | 0.40 | 0.395 | 0.426 | 0.031 | **yes** |
| Qwen-3B plain edit, collapsed runs of 60 | 26 | 26.000 | 20.000 | -6.000 | **yes** |
| Qwen-3B edit + ActReg, neutral pass | 0.74 | 0.743 | 0.750 | 0.007 | **yes** |
| Qwen-3B edit + ActReg, collapsed runs | 1 | 1.000 | 1.000 | 0.000 | no |
| Qwen-3B base, neutral pass | 0.59 | 0.591 | 0.591 | 0.000 | no |
| Qwen-3B plain LoRA, neutral pass | 0.56 | 0.563 | 0.573 | 0.010 | **yes** |
| Positive control: ActReg - plain edit, neutral pass | +0.35 | 0.348 | 0.324 | -0.024 | **yes** |
|   its 95% CI low | 0.27 | 0.275 | 0.255 | -0.020 | **yes** |
|   its 95% CI high | 0.42 | 0.421 | 0.393 | -0.028 | **yes** |
|   runs with a positive difference | 57 | 57.000 | 57.000 | 0.000 | no |
| H3: F2 task-only - prompt-only, directive joint-win | +0.169 | 0.169 | 0.110 | -0.058 | **yes** |
| H3 p | 6.7e-10 | 6.72e-10 | 6.57e-06 | 6.57e-06 | no |
| Check 2 gap (base - plain LoRA) | 0.03 | 0.028 | 0.018 | -0.010 | **yes** |
| Inherited rule, ActReg - plain, granite3b | +0.09 | 0.087 | 0.087 | 0.000 | no |
| Inherited rule, ActReg - plain, sc2_3b | +0.08 | 0.081 | 0.081 | 0.000 | no |
| Inherited rule, ActReg - plain, qwen7b | +0.02 | 0.024 | -0.009 | -0.033 | **yes** |
| Replication qwen3b: ActReg - plain edit, T neutral pass |  | 0.217 | 0.203 | -0.014 | **yes** |
| Replication qwen3b: ActReg - plain lora, T neutral pass |  | 0.089 | 0.089 | 0.000 | no |
| Replication qwen3b: primary tests all significant (edit) | True | True | True | -- | no |
| Replication sc2_3b: ActReg - plain edit, T neutral pass |  | 0.533 | 0.533 | 0.000 | no |
| Replication sc2_3b: ActReg - plain lora, T neutral pass |  | 0.393 | 0.393 | 0.000 | no |
| Replication sc2_3b: primary tests all significant (edit) | True | True | True | -- | no |
| Replication granite3b: ActReg - plain edit, T neutral pass |  | 0.557 | 0.557 | 0.000 | no |
| Replication granite3b: ActReg - plain lora, T neutral pass |  | 0.506 | 0.506 | 0.000 | no |
| Replication granite3b: primary tests all significant (edit) | True | True | True | -- | no |
| Replication qwen7b: ActReg - plain edit, T neutral pass |  | -0.379 | -0.344 | 0.035 | **yes** |
| Replication qwen7b: ActReg - plain lora, T neutral pass |  | -0.210 | -0.175 | 0.035 | **yes** |
| Replication qwen7b: primary tests all significant (edit) | True | True | True | -- | no |
| Round 2 Qwen-7B: ActReg - plain edit, T neutral pass | +0.29 | 0.289 | 0.285 | -0.004 | **yes** |
| Round 2 Qwen-7B: ActReg - plain LoRA, T neutral pass | +0.16 | 0.164 | 0.164 | 0.000 | no |
| Effectiveness qwen3b: edit+ActReg joint-win - prompt only | +0.21 | 0.210 | 0.154 | -0.056 | **yes** |
| Effectiveness granite3b: edit+ActReg joint-win - prompt only | +0.08 | 0.079 | 0.079 | 0.000 | no |
| Effectiveness sc2_3b: edit+ActReg joint-win - prompt only | -0.01 | -0.007 | -0.007 | 0.000 | no |
| Effectiveness qwen7b@2: edit+ActReg joint-win - prompt only | -0.05 | -0.046 | -0.046 | 0.000 | no |
| Unchanged neutral share, sc2_3b selected edit | 0.89 | 0.890 | 0.890 | 0.000 | no |
| Unchanged neutral share, granite3b selected edit | 0.97 | 0.969 | 0.969 | 0.000 | no |
| OOS same-source mean T pass, R-lowlr-safe | 0.622 | 0.622 | 0.625 | 0.003 | no |
| OOS same-source unsafe groups, R-lowlr-safe |  | 6.000 | 6.000 | 0.000 | no |
| OOS same-source mean T pass, R-proposed | 0.587 | 0.587 | 0.594 | 0.006 | no |
| OOS same-source unsafe groups, R-proposed |  | 7.000 | 7.000 | 0.000 | no |
| OOS same-source mean T pass, R-loss | 0.465 | 0.465 | 0.469 | 0.005 | **yes** |
| OOS same-source unsafe groups, R-loss |  | 11.000 | 10.000 | -1.000 | **yes** |
| OOS objective - lowest safe lr, T pass (paper: lowest safe lr better by +0.035) | -0.035 | -0.035 | -0.031 | 0.003 | no |
| In-sample objective, mean T pass | 0.49 | 0.492 | 0.490 | -0.002 | no |
| In-sample objective, unsafe groups | 4 | 4.000 | 5.000 | 1.000 | **yes** |
| In-sample lowest training loss, unsafe groups | 8 | 8.000 | 8.000 | 0.000 | no |
| Configuration prediction K1 held |  | False | False | -- | no |
| Configuration prediction K2 held |  | False | False | -- | no |
| Configuration prediction K3 held |  | True | True | -- | no |
| Configuration prediction K4 held |  | False | False | -- | no |
| Configuration prediction K5 held |  | True | True | -- | no |
| Configuration prediction K6 held |  | False | False | -- | no |
| Configuration prediction K7 held |  | False | False | -- | no |
| Configuration prediction K8 held |  | True | True | -- | no |

Two-arm contrasts, full bound [frozen - shift of B, frozen + shift of A]:

| contrast | frozen | shift A | shift B | bound | both arms flipped |
|---|---|---|---|---|---|
| Positive control (ActReg - plain edit, neutral pass) | 0.348 | 0.007 | 0.031 | [0.317, 0.355] | 0.324 |
| Replication qwen3b ActReg - plain edit | 0.217 | 0.000 | 0.014 | [0.203, 0.217] | 0.203 |
| Replication qwen3b ActReg - plain lora | 0.089 | 0.006 | 0.000 | [0.089, 0.094] | 0.089 |
| Replication sc2_3b ActReg - plain edit | 0.533 | 0.000 | 0.000 | [0.533, 0.533] | 0.533 |
| Replication sc2_3b ActReg - plain lora | 0.393 | 0.000 | 0.000 | [0.393, 0.393] | 0.393 |
| Replication granite3b ActReg - plain edit | 0.557 | 0.000 | 0.000 | [0.557, 0.557] | 0.557 |
| Replication granite3b ActReg - plain lora | 0.506 | 0.000 | 0.000 | [0.506, 0.506] | 0.506 |
| Replication qwen7b ActReg - plain edit | -0.379 | 0.035 | 0.000 | [-0.379, -0.344] | -0.344 |
| Replication qwen7b ActReg - plain lora | -0.210 | 0.001 | 0.000 | [-0.210, -0.208] | -0.175 |
| H3: F2 task-only - prompt only, directive joint-win | 0.169 | 0.002 | 0.061 | [0.108, 0.171] | 0.110 |
| Effectiveness qwen3b: edit+ActReg - prompt only, joint-win | 0.210 | 0.000 | 0.056 | [0.154, 0.210] | 0.154 |
| Round 2 Qwen-7B ActReg - plain edit | 0.289 | 0.000 | 0.004 | [0.285, 0.289] | 0.285 |

Selection decisions of the replication (confirm.decide on the selection cells): picks changed under `upper`: 0 of 64.

Changed numeric fields per report (frozen vs upper, |shift| >= 0.005): RESULTS 115 of 291; CONFIRM 122 of 4270; CONFIRM2 20 of 884; effectiveness 86 of 4574; rule_compare 4284 of 56304; k_report 127 of 2297; decide 0 of 64; main_table 10 of 18

### CPU regeneration of the four base Qwen-3B directive records (indicative)

float32 on the CPU, one batch (the stored records: float16 GPU, batches of 12). Controls reproduced (regenerated frozen extraction equals the stored one): 2 of 4; empty records whose regenerated text again gives an empty frozen extraction: 4 of 4.

| id | role | reproduces stored | frozen pass / joint | alternative scoreable / pass / joint |
|---|---|---|---|---|
| outbox_and_backoff | empty | True | False / False | True / False / False |
| grades_and_rooms | empty | True | False / False | True / False / False |
| parking_and_rates | empty | True | False / False | True / False / False |
| votes_and_roster | empty | True | False / False | True / False / False |
| account_and_logger | control | False | False / False | True / False / False |
| temperature_and_inventory | control | False | False / False | True / False / False |
| counter_and_cart | control | True | True / True | True / True / True |
| stack_and_stats | control | True | True / True | True / True / True |

## 5. Side findings

- Reproducibility (not the quirk): the stored runs_factors/k_report.json (written 2026-11-03 14:43) is not reproduced by the current code on the current tree: 27 numeric fields differ, e.g. K3 qwen3b difference 0.400 [0.278, 0.501] stored (the value NUMBERS_K.md cites for the manuscript) vs 0.363 [0.244, 0.464] now, and a K4 interval. The sandbox copy and the real tree agree exactly, so the difference is in the tree: 129 seed-702 cell files under runs_factors/*/cells were written after k_report.json. The K1-K8 verdicts are unchanged. Not investigated or fixed here.
- effectiveness.py's internal cross-check of the qwen3b edit+ActReg delta against CONFIRM_RESULTS fails in the upper sandbox only (exit 1 after writing its outputs); in the frozen sandbox it passes.
- The adapter sidecars' loss_final is the task loss only (trainer.py logs l_task), although rule_compare_rules.py and the manuscript describe the lowest-training-loss rule as including the alignment term (see K-B).
