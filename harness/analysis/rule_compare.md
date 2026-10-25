# Selection rules compared on the stored grid (configuration paper)

Command: `python -X utf8 harness/analysis/rule_compare.py` (run from `D:\actreg_rr`).
Input trees (read-only): main `D:/actreg_rr/runs` (`<model>/cells/bench__*.json`, `calib_F1/F2.json`), next `D:/actreg_rr_locus/runs_next` (`<model>/cells/nxbench__*.json`); reference `D:\actreg_rr\harness\analysis\select_config.json`.
Cells used per model (main/next): qwen3b 932/306; sc2_3b 122/122; granite3b 122/82; qwen7b 122/122. Adapter sidecars (`<tree>/<model>/adapters/<run>.json`, diag.loss_final) read for R-loss; the confirmatory tree `D:/actreg_rr_locus/runs_confirm` is read by the out-of-sample section.
sha256: `D:/actreg_rr/runs/RESULTS.json` 5962e793157f271606c4c167a8c4440ea863151870364140c9eeb125404c79aa; `D:/actreg_rr/runs/ledger.jsonl` 64d0525580a97ed27bf7fc2cc125f36d01ad1bda80c2c91b29c57a5f5293c1d2; `D:/actreg_rr_locus/runs_next/NEXT_RESULTS.json` b30d25c041920fd6bad09c3e69fba868020eb997c3f1b8358abb5e21ca9295fd.

## DESIGN

Unit: (model, approach) group of select_config.GROUPS; groups with one candidate are listed and excluded from every aggregate; '(escalated)' groups are reported separately and excluded from aggregates. V: first 30 benchmark tasks; T: the remaining 36. Safety margin delta 0.05 on V and on T; a run is collapsed when its T neutral pass < 0.3; R-rewrite identity share <= 0.5; a candidate needs >= 3 runs with both prompts. Bootstrap: k = 5 runs per candidate with replacement, B = 1000, numpy default_rng seed 0; rules see the draw's V means; the pick is scored on the full cell's T. Budget curve: B = 2000, seed 0, k of K candidates without replacement, rules on full-data V means.

The proposed rule was written after these stored runs were seen, so this comparison is in-sample for it; its prospective application in the confirmatory tree (runs_confirm, runs_confirm2) is its only out-of-sample evidence. The inherited rule is a reference row, not a competitor: it used the development split (a different information set; `calib_F1.json`: "argmax(dev joint, dev mean_red); ties by grid order (lambda outer, lr inner)"). The two oracles use T and are upper bounds per axis, not rules; regret is reported per axis, never blended. Gen text is present in every stored record, so the identity share needs no fallback convention. R-loss is the only loss-like rule: lowest final training loss (no executable tests; the training loss on the generator corpus, since the benchmark tasks carry no target to score a validation loss against): mean over the candidate's runs of diag.loss_final from the adapter sidecars, the last step's objective l_task + lambda * gate * l_align (so it includes the alignment term for ActReg settings); runs without a sidecar value are left out of the mean; ties: one-edit, then smaller lambda, then lower lr. A validation loss cannot be computed on V because the benchmark tasks carry no reference refactoring (no target to score a loss against); the only other loss-like rule is the development-split rule, already the reference row. Loss sidecars missing per model (runs without a parseable loss_final, left out of the mean): qwen3b 0 of 344; sc2_3b 0 of 98; granite3b 0 of 88; qwen7b 0 of 98.

| rule | reads | status | definition |
|---|---|---|---|
| R-inherited | nothing (fixed) | reference: the main study's rule, applied before V existed (a different information set; not a competitor) | reference, not a competitor: the main study's development-split rule (argmax of dev joint-win then dev mean_red at the stored grid, calib_F1/F2.json; lr 1e-3 for edits), applied before V existed; a plain approach takes its ActReg counterpart's lr with lambda 0; it sees neither V nor T |
| R-proposed | V only | pre-specified for the confirmatory tree (written after these stored runs were seen: in-sample here) | safe set = candidates with V neutral pass >= base V pass - 0.05; among them max V directive joint-win; no safe setting -> max V neutral pass (flagged); escalation = the three-edit settings join an edit approach's candidates when no one-edit setting is safe (reported as the '(escalated)' groups) |
| R-rewrite | V only | post hoc (its 0.5 identity threshold was chosen after the 89%/97% unchanged figures of the selected settings were known) | R-proposed's safe set, further restricted to V identity share <= 0.5 (share of neutral outputs identical to the base model's neutral output after strip()); max V directive joint-win; if the restriction empties the safe set, R-proposed's pick; no safe setting -> max V neutral pass |
| R-safety | V only | post hoc | max V neutral pass, no constraint |
| R-usefulness | V only | post hoc | max V directive joint-win, no constraint |
| R-lowlr | V only | post hoc | the lowest learning rate in the candidate set; among its settings max V neutral pass |
| R-loss | training logs (nothing from V or T) | post hoc | lowest final training loss (no executable tests; the training loss on the generator corpus, since the benchmark tasks carry no target to score a validation loss against): mean over the candidate's runs of diag.loss_final from the adapter sidecars, the last step's objective l_task + lambda * gate * l_align (so it includes the alignment term for ActReg settings); runs without a sidecar value are left out of the mean; ties: one-edit, then smaller lambda, then lower lr |
| R-none | V only | post hoc | no selection: the unweighted mean over the candidate settings of every outcome (the expected outcome of a random pick) |
| oracle_pass | T | post hoc | upper bound on the safety axis: max T neutral pass among candidates (uses T) |
| oracle_joint | T | post hoc | upper bound on the usefulness axis: max T directive joint-win among candidates with T neutral pass >= base T pass - 0.05; when no candidate is T-safe, max T joint-win among all (flagged) (uses T) |

## Qwen-3B (qwen3b): base V pass 0.567, T pass 0.611, V joint 0.567, T joint 0.333

Inherited reference settings: edit + ActReg lam 3 lr 0.001 (documented (tab:transfer; no calib file)); LoRA + ActReg lam 0.3 lr 0.0003 (calib_F2.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0); LoRA plain lam 0 lr 0.0003 (lr of the inherited LoRA + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 1, rewrite-ok on V 1, safe on T 1; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 12 | 200-211 | 0.614 | 0.628 | 0.036 | 4.01e-05 (0) | 0.655 | 0.352 | 0.000 | 0.000 | 1.165 (166/0) |
| lr 0.001, lam 0, L 25 | 77 | 100-304 | 0.411 | 0.634 | 0.013 | 5.62e-05 (0) | 0.395 | 0.471 | 0.351 | 0.012 | 1.287 (1317/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 77 | 5.62e-05 | 0.395 [0.39, 0.39] | 0.351 | 0.471 [0.47, 0.47] | 0.012 | 1.287 | 0.260 | -0.119 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.39, 0.66] | 0.000 | 0.352 [0.35, 0.47] | 0.000 | 1.165 | 0.000 | 0.000 | no | 0.89 | 0.89 | 0.89 |
| R-rewrite | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.39, 0.66] | 0.000 | 0.352 [0.35, 0.47] | 0.000 | 1.165 | 0.000 | 0.000 | no | 0.89 | 0.89 | 0.89 |
| R-safety | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.39, 0.66] | 0.000 | 0.352 [0.35, 0.47] | 0.000 | 1.165 | 0.000 | 0.000 | no | 0.93 | 0.93 | 0.93 |
| R-usefulness | lr 0.001, lam 0, L 25 | 77 | 5.62e-05 | 0.395 [0.39, 0.66] | 0.351 | 0.471 [0.35, 0.47] | 0.012 | 1.287 | 0.260 | -0.119 | yes | 0.48 | 0.52 | 0.52 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.66, 0.66] | 0.000 | 0.352 [0.35, 0.35] | 0.000 | 1.165 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-loss | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.39, 0.66] | 0.000 | 0.352 [0.35, 0.47] | 0.000 | 1.165 | 0.000 | 0.000 | no | 0.56 | 0.56 | 0.56 |
| R-none | mean of 2 settings | 89 | 4.82e-05 | 0.525 [0.52, 0.52] | 0.175 | 0.411 [0.41, 0.41] | 0.006 | 1.226 | 0.130 | -0.059 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.66, 0.66] | 0.000 | 0.352 [0.35, 0.35] | 0.000 | 1.165 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.66, 0.66] | 0.000 | 0.352 [0.35, 0.35] | 0.000 | 1.165 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |

### edit + ActReg: 2 candidates (group); safe on V 2, rewrite-ok on V 2, safe on T 2; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 3, L 25 | 12 | 200-211 | 0.783 | 0.689 | 0.003 | 1.01e-04 (0) | 0.856 | 0.451 | 0.000 | 0.023 | 0.853 (228/0) |
| lr 0.001, lam 3, L 25 | 71 | 100-304 | 0.769 | 0.680 | 0.027 | 1.27e-04 (0) | 0.724 | 0.435 | 0.014 | 0.056 | 1.232 (1137/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 3, L 25 | 71 | 1.27e-04 | 0.724 [0.72, 0.72] | 0.014 | 0.435 [0.43, 0.43] | 0.056 | 1.232 | 0.132 | 0.017 | no | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.72, 0.86] | 0.000 | 0.451 [0.43, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 0.52 | 0.52 | 0.52 |
| R-rewrite | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.72, 0.86] | 0.000 | 0.451 [0.43, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 0.52 | 0.52 | 0.52 |
| R-safety | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.72, 0.86] | 0.000 | 0.451 [0.43, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 0.59 | 0.59 | 0.59 |
| R-usefulness | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.72, 0.86] | 0.000 | 0.451 [0.43, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 0.52 | 0.52 | 0.52 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.86, 0.86] | 0.000 | 0.451 [0.45, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-loss | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.72, 0.86] | 0.000 | 0.451 [0.43, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 0.57 | 0.57 | 0.57 |
| R-none | mean of 2 settings | 83 | 1.14e-04 | 0.790 [0.79, 0.79] | 0.007 | 0.443 [0.44, 0.44] | 0.040 | 1.043 | 0.066 | 0.008 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.86, 0.86] | 0.000 | 0.451 [0.45, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.86, 0.86] | 0.000 | 0.451 [0.45, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |

### LoRA plain: 2 candidates (group); safe on V 1, rewrite-ok on V 1, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L all (LoRA) | 66 | 100-205 | 0.689 | 0.758 | 0.000 | 8.67e-06 (0) | 0.462 | 0.486 | 0.182 | 0.000 | 1.294 (1155/0) |
| lr 0.001, lam 0, L all (LoRA) | 12 | 200-211 | 0.283 | 0.233 | 0.000 | 1.44e-02 (0) | 0.155 | 0.146 | 0.833 | 0.000 | 1.241 (63/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| R-proposed | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 0.99 | 0.99 | 0.99 |
| R-rewrite | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 0.99 | 0.99 | 0.99 |
| R-safety | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 0.98 | 0.98 | 0.98 |
| R-usefulness | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| R-lowlr | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| R-loss | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 0.98 | 0.98 | 0.98 |
| R-none | mean of 2 settings | 78 | 7.19e-03 | 0.309 [0.31, 0.31] | 0.508 | 0.316 [0.32, 0.32] | 0.000 | 1.267 | 0.154 | 0.170 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |

### LoRA + ActReg: 3 candidates (group); safe on V 1, rewrite-ok on V 1, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0.3, L all (LoRA) | 60 | 100-159 | 0.611 | 0.678 | 0.001 | 1.42e-05 (0) | 0.467 | 0.456 | 0.133 | 0.004 | 1.276 (984/0) |
| lr 0.001, lam 0.3, L all (LoRA) | 12 | 200-211 | 0.211 | 0.183 | 0.000 | 4.87e-02 (0) | 0.102 | 0.120 | 0.917 | 0.000 | 1.207 (52/0) |
| lr 0.001, lam 3, L all (LoRA) | 12 | 200-211 | 0.239 | 0.194 | 0.000 | 9.69e-02 (0) | 0.130 | 0.104 | 0.833 | 0.000 | 1.263 (45/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| R-proposed | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 0.98 | 0.98 | 0.98 |
| R-rewrite | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 0.98 | 0.98 | 0.98 |
| R-safety | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 0.98 | 0.98 | 0.98 |
| R-usefulness | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| R-lowlr | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| R-loss | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 0.99 | 0.99 | 0.99 |
| R-none | mean of 3 settings | 84 | 4.86e-02 | 0.233 [0.23, 0.23] | 0.628 | 0.227 [0.23, 0.23] | 0.001 | 1.249 | 0.234 | 0.229 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 1.00 | 1.00 | 1.00 |

### 3 edits plain: 1 candidate (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0, L 15, 20, 25 | 5 | 300-304 | 0.413 | 0.567 | 0.000 | 1.41e-05 (0) | 0.428 | 0.494 | 0.000 | 0.000 | 1.296 (89/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-rewrite | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-safety | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-usefulness | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-lowlr | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-loss | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_pass | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_joint | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |

### 3 edits + ActReg: 1 candidate (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 3, L 15, 20, 25 | 5 | 300-304 | 0.387 | 0.487 | 0.000 | 6.03e-05 (0) | 0.356 | 0.361 | 0.400 | 0.000 | 1.251 (66/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-rewrite | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-safety | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-usefulness | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-lowlr | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-loss | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_pass | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_joint | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |

### Matched budget: edit + ActReg restricted to the plain edit's learning rates [0.0003, 0.001], one lambda at a time (1 lambdas with both rates)

| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |
|---|---|---|---|---|---|---|---|
| 3.0 | R-inherited | lr 0.001, lam 3, L 25 | 0.724 | 0.435 | 0.056 | 0.132 | 0.017 |
| 3.0 | R-proposed | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-rewrite | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-safety | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-usefulness | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-lowlr | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-loss | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-none | mean of 2 settings | 0.790 | 0.443 | 0.040 | 0.066 | 0.008 |
| 3.0 | oracle_pass | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | oracle_joint | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |

Mean over lambdas: R-inherited T pass 0.724, T joint 0.435, unchanged 0.056; R-proposed T pass 0.856, T joint 0.451, unchanged 0.023; R-rewrite T pass 0.856, T joint 0.451, unchanged 0.023; R-safety T pass 0.856, T joint 0.451, unchanged 0.023; R-usefulness T pass 0.856, T joint 0.451, unchanged 0.023; R-lowlr T pass 0.856, T joint 0.451, unchanged 0.023; R-loss T pass 0.856, T joint 0.451, unchanged 0.023; R-none T pass 0.790, T joint 0.443, unchanged 0.040; oracle_pass T pass 0.856, T joint 0.451, unchanged 0.023; oracle_joint T pass 0.856, T joint 0.451, unchanged 0.023

## StarCoder2-3B (sc2_3b): base V pass 0.733, T pass 0.778, V joint 0.667, T joint 0.583

Inherited reference settings: edit + ActReg lam 0.3 lr 0.001 (calib_F1.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.107 | 0.580 | 0.000 | 1.79e-04 (0) | 0.389 | 0.333 | 0.400 | 0.028 | 0.955 (71/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.187 | 0.628 | 0.000 | 5.72e-05 (0) | 0.133 | 0.335 | 0.966 | 0.008 | 1.112 (357/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 0.966 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-proposed | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 0.966 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-rewrite | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 0.966 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-safety | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 0.966 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-usefulness | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 0.966 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.78 | 0.78 | 0.22 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.002 | yes | 1.00 | 0.00 | 1.00 |
| R-loss | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 0.966 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-none | mean of 2 settings | 34 | 1.18e-04 | 0.261 [0.26, 0.26] | 0.683 | 0.334 [0.33, 0.33] | 0.018 | 1.034 | 0.128 | 0.001 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.002 | yes | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 0.966 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 1.00 | 1.00 | 0.00 |

### edit + ActReg: 7 candidates (group); safe on V 2, rewrite-ok on V 0, safe on T 4; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0.3, L 25 | 24 | 100-123 | 0.172 | 0.604 | 0.000 | 1.41e-04 (0) | 0.277 | 0.325 | 0.583 | 0.007 | 1.005 (313/0) |
| lr 0.0003, lam 1, L 25 | 5 | 300-304 | 0.627 | 0.460 | 0.160 | 1.27e-02 (0) | 0.822 | 0.544 | 0.000 | 0.189 | 1.085 (121/0) |
| lr 0.001, lam 1, L 25 | 5 | 300-304 | 0.287 | 0.540 | 0.027 | 2.93e-04 (0) | 0.500 | 0.350 | 0.000 | 0.056 | 0.921 (80/0) |
| lr 0.0003, lam 3, L 25 | 5 | 300-304 | 0.860 | 0.580 | 0.680 | 3.68e-02 (0) | 0.772 | 0.556 | 0.000 | 0.817 | 0.937 (134/0) |
| lr 0.001, lam 3, L 25 | 5 | 300-304 | 0.420 | 0.580 | 0.133 | 3.02e-03 (0) | 0.650 | 0.417 | 0.000 | 0.194 | 0.984 (96/0) |
| lr 0.0003, lam 10, L 25 | 5 | 300-304 | 0.840 | 0.713 | 0.827 | 8.56e-02 (0) | 0.806 | 0.572 | 0.000 | 0.906 | 1.018 (133/0) |
| lr 0.001, lam 10, L 25 | 5 | 300-304 | 0.587 | 0.473 | 0.267 | 1.47e-02 (0) | 0.756 | 0.450 | 0.000 | 0.417 | 0.907 (116/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0.3, L 25 | 24 | 1.41e-04 | 0.277 [0.28, 0.28] | 0.583 | 0.325 [0.33, 0.33] | 0.007 | 1.005 | 0.546 | 0.247 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.81, 0.81] | 0.000 | 0.572 [0.57, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 1.00 | 1.00 | 0.00 |
| R-rewrite | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.76, 0.82] | 0.000 | 0.572 [0.45, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 0.79 | 0.79 | 0.05 |
| R-safety | lr 0.0003, lam 3, L 25 | 5 | 3.68e-02 | 0.772 [0.77, 0.77] | 0.000 | 0.556 [0.56, 0.56] | 0.817 | 0.937 | 0.050 | 0.017 | no | 0.99 | 0.01 | 0.00 |
| R-usefulness | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.81, 0.81] | 0.000 | 0.572 [0.57, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 0.98 | 0.98 | 0.00 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 5 | 3.68e-02 | 0.772 [0.77, 0.77] | 0.000 | 0.556 [0.56, 0.56] | 0.817 | 0.937 | 0.050 | 0.017 | no | 0.99 | 0.01 | 0.00 |
| R-loss | lr 0.001, lam 0.3, L 25 | 24 | 1.41e-04 | 0.277 [0.28, 0.28] | 0.583 | 0.325 [0.33, 0.33] | 0.007 | 1.005 | 0.546 | 0.247 | yes | 0.98 | 0.00 | 0.00 |
| R-none | mean of 7 settings | 54 | 2.19e-02 | 0.655 [0.65, 0.65] | 0.083 | 0.459 [0.46, 0.46] | 0.369 | 0.980 | 0.168 | 0.113 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 1, L 25 | 5 | 1.27e-02 | 0.822 [0.82, 0.82] | 0.000 | 0.544 [0.54, 0.54] | 0.189 | 1.085 | 0.000 | 0.028 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.81, 0.81] | 0.000 | 0.572 [0.57, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### 3 edits plain: 1 candidate (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0, L 15, 21, 25 | 5 | 300-304 | 0.360 | 0.607 | 0.000 | 1.94e-05 (0) | 0.189 | 0.350 | 0.800 | 0.000 | 1.210 (63/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-rewrite | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-safety | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-usefulness | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-lowlr | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-loss | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_pass | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_joint | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 0.800 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |

### 3 edits + ActReg: 1 candidate (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 3, L 15, 21, 25 | 5 | 300-304 | 0.467 | 0.480 | 0.060 | 4.11e-05 (0) | 0.272 | 0.422 | 0.800 | 0.022 | 1.233 (76/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-rewrite | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-safety | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-usefulness | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-lowlr | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-loss | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_pass | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_joint | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |

### edit plain (escalated): 3 candidates (escalated); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.107 | 0.580 | 0.000 | 1.79e-04 (0) | 0.389 | 0.333 | 0.400 | 0.028 | 0.955 (71/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.187 | 0.628 | 0.000 | 5.72e-05 (0) | 0.133 | 0.335 | 0.966 | 0.008 | 1.112 (357/0) |
| lr 0.001, lam 0, L 15, 21, 25 | 5 | 300-304 | 0.360 | 0.607 | 0.000 | 1.94e-05 (0) | 0.189 | 0.350 | 0.800 | 0.000 | 1.210 (63/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 0.966 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.015 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 0.800 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-rewrite | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 0.800 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-safety | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 0.800 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-usefulness | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 0.966 | 0.335 [0.33, 0.35] | 0.008 | 1.112 | 0.256 | 0.015 | yes | 0.52 | 0.38 | 0.11 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.017 | yes | 1.00 | 0.00 | 1.00 |
| R-loss | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.19, 0.19] | 0.800 | 0.350 [0.35, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-none | mean of 3 settings | 39 | 8.54e-05 | 0.237 [0.24, 0.24] | 0.722 | 0.340 [0.34, 0.34] | 0.012 | 1.092 | 0.152 | 0.010 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.017 | yes | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.19, 0.19] | 0.800 | 0.350 [0.35, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 1.00 | 1.00 | 0.00 |

### Matched budget: edit + ActReg restricted to the plain edit's learning rates [0.0003, 0.001], one lambda at a time (3 lambdas with both rates)

| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |
|---|---|---|---|---|---|---|---|
| 1.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 1.0 | R-proposed | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-rewrite | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-safety | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-usefulness | lr 0.001, lam 1, L 25 | 0.500 | 0.350 | 0.056 | 0.322 | 0.194 |
| 1.0 | R-lowlr | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-loss | lr 0.001, lam 1, L 25 | 0.500 | 0.350 | 0.056 | 0.322 | 0.194 |
| 1.0 | R-none | mean of 2 settings | 0.661 | 0.447 | 0.122 | 0.161 | 0.097 |
| 1.0 | oracle_pass | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | oracle_joint | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 3.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 3.0 | R-proposed | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 3.0 | R-rewrite | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 3.0 | R-safety | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 3.0 | R-usefulness | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 3.0 | R-lowlr | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 3.0 | R-loss | lr 0.001, lam 3, L 25 | 0.650 | 0.417 | 0.194 | 0.122 | 0.139 |
| 3.0 | R-none | mean of 2 settings | 0.711 | 0.486 | 0.506 | 0.061 | 0.069 |
| 3.0 | oracle_pass | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 3.0 | oracle_joint | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
| 10.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 10.0 | R-proposed | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | R-rewrite | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | R-safety | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | R-usefulness | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | R-lowlr | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | R-loss | lr 0.001, lam 10, L 25 | 0.756 | 0.450 | 0.417 | 0.050 | 0.122 |
| 10.0 | R-none | mean of 2 settings | 0.781 | 0.511 | 0.661 | 0.025 | 0.061 |
| 10.0 | oracle_pass | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | oracle_joint | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |

Mean over lambdas: R-proposed T pass 0.800, T joint 0.557, unchanged 0.637; R-rewrite T pass 0.800, T joint 0.557, unchanged 0.637; R-safety T pass 0.800, T joint 0.557, unchanged 0.637; R-usefulness T pass 0.693, T joint 0.493, unchanged 0.593; R-lowlr T pass 0.800, T joint 0.557, unchanged 0.637; R-loss T pass 0.635, T joint 0.406, unchanged 0.222; R-none T pass 0.718, T joint 0.481, unchanged 0.430; oracle_pass T pass 0.800, T joint 0.557, unchanged 0.637; oracle_joint T pass 0.800, T joint 0.557, unchanged 0.637

## Granite-3B (granite3b): base V pass 1.000, T pass 1.000, V joint 0.400, T joint 0.694

Inherited reference settings: edit + ActReg lam 1 lr 0.001 (calib_F1.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 15 | 5 | 300-304 | 0.340 | 0.713 | 0.000 | 9.47e-05 (0) | 0.183 | 0.333 | 1.000 | 0.000 | 1.183 (60/0) |
| lr 0.001, lam 0, L 15 | 29 | 100-304 | 0.338 | 0.689 | 0.000 | 7.49e-05 (0) | 0.220 | 0.327 | 0.690 | 0.000 | 1.130 (342/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 15 | 29 | 7.49e-05 | 0.220 [0.22, 0.22] | 0.690 | 0.327 [0.33, 0.33] | 0.000 | 1.130 | 0.000 | 0.007 | yes | 1.00 | 0.00 | 1.00 |
| R-proposed | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-rewrite | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-safety | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-usefulness | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.63 | 0.63 | 0.37 |
| R-lowlr | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.18] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-loss | lr 0.001, lam 0, L 15 | 29 | 7.49e-05 | 0.220 [0.18, 0.22] | 0.690 | 0.327 [0.33, 0.33] | 0.000 | 1.130 | 0.000 | 0.007 | yes | 0.78 | 0.22 | 0.78 |
| R-none | mean of 2 settings | 34 | 8.48e-05 | 0.202 [0.20, 0.20] | 0.845 | 0.330 [0.33, 0.33] | 0.000 | 1.156 | 0.018 | 0.003 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.001, lam 0, L 15 | 29 | 7.49e-05 | 0.220 [0.22, 0.22] | 0.690 | 0.327 [0.33, 0.33] | 0.000 | 1.130 | 0.000 | 0.007 | yes | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.18] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 1.00 | 1.00 | 0.00 |

### edit + ActReg: 6 candidates (group); safe on V 1, rewrite-ok on V 0, safe on T 1; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 15 | 5 | 300-304 | 0.653 | 0.467 | 0.433 | 8.25e-04 (0) | 0.700 | 0.344 | 0.000 | 0.517 | 1.336 (74/0) |
| lr 0.001, lam 1, L 15 | 29 | 100-304 | 0.434 | 0.647 | 0.003 | 9.11e-05 (0) | 0.318 | 0.317 | 0.276 | 0.009 | 1.162 (335/0) |
| lr 0.0003, lam 3, L 15 | 5 | 300-304 | 0.927 | 0.407 | 0.727 | 7.00e-03 (0) | 0.872 | 0.450 | 0.000 | 0.767 | 1.729 (96/0) |
| lr 0.001, lam 3, L 15 | 5 | 300-304 | 0.507 | 0.527 | 0.007 | 1.31e-04 (0) | 0.506 | 0.250 | 0.000 | 0.067 | 0.970 (48/0) |
| lr 0.0003, lam 10, L 15 | 5 | 300-304 | 1.000 | 0.460 | 0.947 | 5.31e-02 (0) | 1.000 | 0.717 | 0.000 | 0.933 | 1.904 (143/0) |
| lr 0.001, lam 10, L 15 | 5 | 300-304 | 0.667 | 0.567 | 0.073 | 3.15e-04 (0) | 0.739 | 0.328 | 0.000 | 0.233 | 0.731 (78/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 1, L 15 | 29 | 9.11e-05 | 0.318 [0.32, 0.32] | 0.276 | 0.317 [0.32, 0.32] | 0.009 | 1.162 | 0.682 | 0.400 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-rewrite | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-safety | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 0.99 | 0.99 | 0.99 |
| R-usefulness | lr 0.001, lam 1, L 15 | 29 | 9.11e-05 | 0.318 [0.32, 0.74] | 0.276 | 0.317 [0.32, 0.33] | 0.009 | 1.162 | 0.682 | 0.400 | yes | 0.94 | 0.00 | 0.00 |
| R-lowlr | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 0.99 | 0.99 | 0.99 |
| R-loss | lr 0.001, lam 1, L 15 | 29 | 9.11e-05 | 0.318 [0.32, 0.51] | 0.276 | 0.317 [0.25, 0.32] | 0.009 | 1.162 | 0.682 | 0.400 | yes | 0.87 | 0.00 | 0.00 |
| R-none | mean of 6 settings | 54 | 1.02e-02 | 0.689 [0.69, 0.69] | 0.046 | 0.401 [0.40, 0.40] | 0.421 | 1.305 | 0.311 | 0.316 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |

### Matched budget: edit + ActReg restricted to the plain edit's learning rates [0.0003, 0.001], one lambda at a time (3 lambdas with both rates)

| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |
|---|---|---|---|---|---|---|---|
| 1.0 | R-inherited | lr 0.001, lam 1, L 15 | 0.318 | 0.317 | 0.009 | 0.382 | 0.027 |
| 1.0 | R-proposed | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
| 1.0 | R-rewrite | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
| 1.0 | R-safety | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
| 1.0 | R-usefulness | lr 0.001, lam 1, L 15 | 0.318 | 0.317 | 0.009 | 0.382 | 0.027 |
| 1.0 | R-lowlr | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
| 1.0 | R-loss | lr 0.001, lam 1, L 15 | 0.318 | 0.317 | 0.009 | 0.382 | 0.027 |
| 1.0 | R-none | mean of 2 settings | 0.509 | 0.331 | 0.263 | 0.191 | 0.014 |
| 1.0 | oracle_pass | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
| 1.0 | oracle_joint | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
| 3.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 3.0 | R-proposed | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
| 3.0 | R-rewrite | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
| 3.0 | R-safety | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
| 3.0 | R-usefulness | lr 0.001, lam 3, L 15 | 0.506 | 0.250 | 0.067 | 0.367 | 0.200 |
| 3.0 | R-lowlr | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
| 3.0 | R-loss | lr 0.001, lam 3, L 15 | 0.506 | 0.250 | 0.067 | 0.367 | 0.200 |
| 3.0 | R-none | mean of 2 settings | 0.689 | 0.350 | 0.417 | 0.183 | 0.100 |
| 3.0 | oracle_pass | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
| 3.0 | oracle_joint | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
| 10.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 10.0 | R-proposed | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | R-rewrite | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | R-safety | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | R-usefulness | lr 0.001, lam 10, L 15 | 0.739 | 0.328 | 0.233 | 0.261 | 0.389 |
| 10.0 | R-lowlr | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | R-loss | lr 0.001, lam 10, L 15 | 0.739 | 0.328 | 0.233 | 0.261 | 0.389 |
| 10.0 | R-none | mean of 2 settings | 0.869 | 0.522 | 0.583 | 0.131 | 0.194 |
| 10.0 | oracle_pass | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | oracle_joint | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |

Mean over lambdas: R-inherited T pass 0.318, T joint 0.317, unchanged 0.009; R-proposed T pass 0.857, T joint 0.504, unchanged 0.739; R-rewrite T pass 0.857, T joint 0.504, unchanged 0.739; R-safety T pass 0.857, T joint 0.504, unchanged 0.739; R-usefulness T pass 0.521, T joint 0.298, unchanged 0.103; R-lowlr T pass 0.857, T joint 0.504, unchanged 0.739; R-loss T pass 0.521, T joint 0.298, unchanged 0.103; R-none T pass 0.689, T joint 0.401, unchanged 0.421; oracle_pass T pass 0.857, T joint 0.504, unchanged 0.739; oracle_joint T pass 0.857, T joint 0.504, unchanged 0.739

## Qwen-7B (qwen7b): base V pass 0.200, T pass 0.194, V joint 0.600, T joint 0.583

Inherited reference settings: edit + ActReg lam 1 lr 0.001 (calib_F1.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 1; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.013 | 0.827 | 0.000 | 3.74e-04 (0) | 0.156 | 0.594 | 1.000 | 0.000 | 1.323 (107/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.011 | 0.832 | 0.000 | 9.34e-05 (0) | 0.053 | 0.579 | 0.966 | 0.000 | 1.384 (605/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.05] | 0.966 | 0.579 [0.58, 0.58] | 0.000 | 1.384 | 0.103 | 0.016 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 1.000 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-rewrite | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 1.000 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-safety | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 1.000 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-usefulness | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.16] | 0.966 | 0.579 [0.58, 0.59] | 0.000 | 1.384 | 0.103 | 0.016 | yes | 0.55 | 0.45 | 0.45 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 1.000 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-loss | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.05] | 0.966 | 0.579 [0.58, 0.58] | 0.000 | 1.384 | 0.103 | 0.016 | yes | 1.00 | 0.00 | 0.00 |
| R-none | mean of 2 settings | 34 | 2.33e-04 | 0.104 [0.10, 0.10] | 0.983 | 0.586 [0.59, 0.59] | 0.000 | 1.354 | 0.051 | 0.008 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 1.000 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 1.000 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |

### edit + ActReg: 6 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 5; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 5 | 300-304 | 0.073 | 0.713 | 0.000 | 7.20e-04 (0) | 0.283 | 0.506 | 0.400 | 0.011 | 1.237 (91/0) |
| lr 0.001, lam 1, L 25 | 29 | 100-304 | 0.006 | 0.816 | 0.000 | 1.04e-04 (0) | 0.111 | 0.578 | 1.000 | 0.000 | 1.382 (603/0) |
| lr 0.0003, lam 3, L 25 | 5 | 300-304 | 0.080 | 0.700 | 0.000 | 1.50e-03 (0) | 0.206 | 0.511 | 0.800 | 0.006 | 1.198 (92/0) |
| lr 0.001, lam 3, L 25 | 5 | 300-304 | 0.033 | 0.800 | 0.000 | 1.44e-04 (0) | 0.272 | 0.578 | 0.800 | 0.000 | 1.349 (104/0) |
| lr 0.0003, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.707 | 0.000 | 6.53e-03 (0) | 0.250 | 0.417 | 0.800 | 0.006 | 1.187 (75/0) |
| lr 0.001, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.807 | 0.000 | 2.00e-04 (0) | 0.256 | 0.578 | 0.800 | 0.017 | 1.350 (104/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.11] | 1.000 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.172 | 0.000 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.800 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-rewrite | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.800 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-safety | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.800 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-usefulness | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.27] | 1.000 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.172 | 0.000 | yes | 0.55 | 0.14 | 0.00 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.800 | 0.511 [0.42, 0.51] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.49 | 0.00 | 0.38 |
| R-loss | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.27] | 1.000 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.172 | 0.000 | yes | 0.74 | 0.23 | 0.00 |
| R-none | mean of 6 settings | 54 | 1.53e-03 | 0.230 [0.23, 0.23] | 0.767 | 0.528 [0.53, 0.53] | 0.006 | 1.284 | 0.054 | 0.050 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 1, L 25 | 5 | 7.20e-04 | 0.283 [0.28, 0.28] | 0.400 | 0.506 [0.51, 0.51] | 0.011 | 1.237 | 0.000 | 0.072 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 3, L 25 | 5 | 1.44e-04 | 0.272 [0.27, 0.27] | 0.800 | 0.578 [0.58, 0.58] | 0.000 | 1.349 | 0.011 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### 3 edits plain: 1 candidate (group); safe on V 1, rewrite-ok on V 1, safe on T 1; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0, L 13, 19, 25 | 5 | 300-304 | 0.600 | 0.907 | 0.000 | 1.09e-05 (0) | 0.439 | 0.572 | 0.200 | 0.000 | 1.261 (103/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-rewrite | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-safety | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-usefulness | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-lowlr | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-loss | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_pass | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_joint | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.200 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |

### 3 edits + ActReg: 1 candidate (group); safe on V 1, rewrite-ok on V 1, safe on T 1; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 3, L 13, 19, 25 | 5 | 300-304 | 0.527 | 0.927 | 0.000 | 1.30e-05 (0) | 0.450 | 0.567 | 0.200 | 0.006 | 1.258 (102/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-rewrite | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-safety | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-usefulness | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-lowlr | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-loss | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_pass | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_joint | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.200 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |

### edit plain (escalated): 3 candidates (escalated); safe on V 1, rewrite-ok on V 1, safe on T 2; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.013 | 0.827 | 0.000 | 3.74e-04 (0) | 0.156 | 0.594 | 1.000 | 0.000 | 1.323 (107/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.011 | 0.832 | 0.000 | 9.34e-05 (0) | 0.053 | 0.579 | 0.966 | 0.000 | 1.384 (605/0) |
| lr 0.001, lam 0, L 13, 19, 25 | 5 | 300-304 | 0.600 | 0.907 | 0.000 | 1.09e-05 (0) | 0.439 | 0.572 | 0.200 | 0.000 | 1.261 (103/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.05] | 0.966 | 0.579 [0.58, 0.58] | 0.000 | 1.384 | 0.386 | 0.016 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.200 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-rewrite | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.200 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-safety | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.200 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-usefulness | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.200 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 0.99 | 0.00 | 0.99 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 1.000 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.283 | 0.000 | no | 1.00 | 1.00 | 0.00 |
| R-loss | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.200 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-none | mean of 3 settings | 39 | 1.59e-04 | 0.216 [0.22, 0.22] | 0.722 | 0.582 [0.58, 0.58] | 0.000 | 1.323 | 0.223 | 0.013 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.200 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 1.000 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.283 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### edit + ActReg (escalated): 7 candidates (escalated); safe on V 1, rewrite-ok on V 1, safe on T 6; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 5 | 300-304 | 0.073 | 0.713 | 0.000 | 7.20e-04 (0) | 0.283 | 0.506 | 0.400 | 0.011 | 1.237 (91/0) |
| lr 0.001, lam 1, L 25 | 29 | 100-304 | 0.006 | 0.816 | 0.000 | 1.04e-04 (0) | 0.111 | 0.578 | 1.000 | 0.000 | 1.382 (603/0) |
| lr 0.0003, lam 3, L 25 | 5 | 300-304 | 0.080 | 0.700 | 0.000 | 1.50e-03 (0) | 0.206 | 0.511 | 0.800 | 0.006 | 1.198 (92/0) |
| lr 0.001, lam 3, L 25 | 5 | 300-304 | 0.033 | 0.800 | 0.000 | 1.44e-04 (0) | 0.272 | 0.578 | 0.800 | 0.000 | 1.349 (104/0) |
| lr 0.0003, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.707 | 0.000 | 6.53e-03 (0) | 0.250 | 0.417 | 0.800 | 0.006 | 1.187 (75/0) |
| lr 0.001, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.807 | 0.000 | 2.00e-04 (0) | 0.256 | 0.578 | 0.800 | 0.017 | 1.350 (104/0) |
| lr 0.001, lam 3, L 13, 19, 25 | 5 | 300-304 | 0.527 | 0.927 | 0.000 | 1.30e-05 (0) | 0.450 | 0.567 | 0.200 | 0.006 | 1.258 (102/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.11] | 1.000 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.339 | 0.000 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.200 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-rewrite | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.200 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-safety | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.200 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-usefulness | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.200 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 0.99 | 0.00 | 0.99 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.800 | 0.511 [0.42, 0.51] | 0.006 | 1.198 | 0.244 | 0.067 | no | 0.48 | 0.00 | 0.00 |
| R-loss | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.200 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-none | mean of 7 settings | 59 | 1.32e-03 | 0.261 [0.26, 0.26] | 0.686 | 0.533 [0.53, 0.53] | 0.006 | 1.280 | 0.189 | 0.044 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.200 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 3, L 25 | 5 | 1.44e-04 | 0.272 [0.27, 0.27] | 0.800 | 0.578 [0.58, 0.58] | 0.000 | 1.349 | 0.178 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### Matched budget: edit + ActReg restricted to the plain edit's learning rates [0.0003, 0.001], one lambda at a time (3 lambdas with both rates)

| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |
|---|---|---|---|---|---|---|---|
| 1.0 | R-inherited | lr 0.001, lam 1, L 25 | 0.111 | 0.578 | 0.000 | 0.172 | -0.072 |
| 1.0 | R-proposed | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-rewrite | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-safety | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-usefulness | lr 0.001, lam 1, L 25 | 0.111 | 0.578 | 0.000 | 0.172 | -0.072 |
| 1.0 | R-lowlr | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-loss | lr 0.001, lam 1, L 25 | 0.111 | 0.578 | 0.000 | 0.172 | -0.072 |
| 1.0 | R-none | mean of 2 settings | 0.197 | 0.542 | 0.006 | 0.086 | -0.036 |
| 1.0 | oracle_pass | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | oracle_joint | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 3.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 3.0 | R-proposed | lr 0.0003, lam 3, L 25 | 0.206 | 0.511 | 0.006 | 0.067 | 0.067 |
| 3.0 | R-rewrite | lr 0.0003, lam 3, L 25 | 0.206 | 0.511 | 0.006 | 0.067 | 0.067 |
| 3.0 | R-safety | lr 0.0003, lam 3, L 25 | 0.206 | 0.511 | 0.006 | 0.067 | 0.067 |
| 3.0 | R-usefulness | lr 0.001, lam 3, L 25 | 0.272 | 0.578 | 0.000 | 0.000 | 0.000 |
| 3.0 | R-lowlr | lr 0.0003, lam 3, L 25 | 0.206 | 0.511 | 0.006 | 0.067 | 0.067 |
| 3.0 | R-loss | lr 0.001, lam 3, L 25 | 0.272 | 0.578 | 0.000 | 0.000 | 0.000 |
| 3.0 | R-none | mean of 2 settings | 0.239 | 0.544 | 0.003 | 0.033 | 0.033 |
| 3.0 | oracle_pass | lr 0.001, lam 3, L 25 | 0.272 | 0.578 | 0.000 | 0.000 | 0.000 |
| 3.0 | oracle_joint | lr 0.001, lam 3, L 25 | 0.272 | 0.578 | 0.000 | 0.000 | 0.000 |
| 10.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 10.0 | R-proposed | lr 0.0003, lam 10, L 25 | 0.250 | 0.417 | 0.006 | 0.006 | 0.161 |
| 10.0 | R-rewrite | lr 0.0003, lam 10, L 25 | 0.250 | 0.417 | 0.006 | 0.006 | 0.161 |
| 10.0 | R-safety | lr 0.0003, lam 10, L 25 | 0.250 | 0.417 | 0.006 | 0.006 | 0.161 |
| 10.0 | R-usefulness | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |
| 10.0 | R-lowlr | lr 0.0003, lam 10, L 25 | 0.250 | 0.417 | 0.006 | 0.006 | 0.161 |
| 10.0 | R-loss | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |
| 10.0 | R-none | mean of 2 settings | 0.253 | 0.497 | 0.011 | 0.003 | 0.081 |
| 10.0 | oracle_pass | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |
| 10.0 | oracle_joint | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |

Mean over lambdas: R-inherited T pass 0.111, T joint 0.578, unchanged 0.000; R-proposed T pass 0.246, T joint 0.478, unchanged 0.007; R-rewrite T pass 0.246, T joint 0.478, unchanged 0.007; R-safety T pass 0.246, T joint 0.478, unchanged 0.007; R-usefulness T pass 0.213, T joint 0.578, unchanged 0.006; R-lowlr T pass 0.246, T joint 0.478, unchanged 0.007; R-loss T pass 0.213, T joint 0.578, unchanged 0.006; R-none T pass 0.230, T joint 0.528, unchanged 0.006; oracle_pass T pass 0.270, T joint 0.554, unchanged 0.009; oracle_joint T pass 0.270, T joint 0.554, unchanged 0.009

## Cross-model summary (groups with more than one candidate: 10 of 19; 6 single-candidate groups excluded)

| rule | groups | unsafe on T | mean T pass | mean T joint | mean unchanged | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint | mean share full pick | mean hit oracle joint | mean hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | 10 | 9 | 0.316 | 0.431 | 0.010 | 0.215 [0.22, 0.22] | 0.057 [0.06, 0.06] | 3 | 5 | 1.00 | 0.30 | 0.30 |
| R-proposed | 10 | 4 | 0.492 | 0.481 | 0.188 | 0.039 [0.02, 0.08] | 0.007 [-0.00, 0.04] | 8 | 8 | 0.80 | 0.76 | 0.59 |
| R-rewrite | 10 | 4 | 0.492 | 0.481 | 0.188 | 0.039 [0.02, 0.08] | 0.007 [-0.00, 0.04] | 8 | 8 | 0.78 | 0.74 | 0.60 |
| R-safety | 10 | 4 | 0.489 | 0.479 | 0.179 | 0.042 [0.02, 0.08] | 0.008 [-0.00, 0.04] | 7 | 7 | 0.81 | 0.67 | 0.60 |
| R-usefulness | 10 | 8 | 0.378 | 0.458 | 0.096 | 0.153 [0.08, 0.17] | 0.030 [0.03, 0.05] | 4 | 8 | 0.74 | 0.60 | 0.41 |
| R-lowlr | 10 | 4 | 0.515 | 0.479 | 0.181 | 0.016 [0.01, 0.02] | 0.009 [0.01, 0.02] | 8 | 6 | 0.95 | 0.70 | 0.74 |
| R-loss | 10 | 8 | 0.355 | 0.421 | 0.005 | 0.176 [0.16, 0.22] | 0.067 [0.05, 0.09] | 5 | 5 | 0.85 | 0.45 | 0.39 |
| R-none | 10 | 8 | 0.400 | 0.404 | 0.086 | 0.131 [0.13, 0.13] | 0.084 [0.08, 0.08] | 0 | 0 | -- | -- | -- |
| oracle_pass | 10 | 4 | 0.531 | 0.477 | 0.119 | 0.000 [0.00, 0.00] | 0.011 [0.01, 0.01] | 0 | 0 | 1.00 | 0.60 | 1.00 |
| oracle_joint | 10 | 4 | 0.499 | 0.487 | 0.187 | 0.032 [0.03, 0.03] | 0.000 [0.00, 0.00] | 0 | 0 | 1.00 | 1.00 | 0.60 |

'best' counts groups where the rule's T outcome ties or exceeds every V-only selector's and the reference's. Regret intervals: per bootstrap draw the mean over groups, 2.5/97.5 percentiles.

### Pick agreement (share of multi-candidate groups where both rules pick the same cell; n groups)

| | R-inherited | R-proposed | R-rewrite | R-safety | R-usefulness | R-lowlr | R-loss | oracle_pass | oracle_joint |
|---|---|---|---|---|---|---|---|---|---|
| R-inherited | 1.00 (10) | 0.30 (10) | 0.30 (10) | 0.30 (10) | 0.70 (10) | 0.20 (10) | 0.80 (10) | 0.30 (10) | 0.30 (10) |
| R-proposed | 0.30 (10) | 1.00 (10) | 1.00 (10) | 0.90 (10) | 0.60 (10) | 0.80 (10) | 0.50 (10) | 0.60 (10) | 0.90 (10) |
| R-rewrite | 0.30 (10) | 1.00 (10) | 1.00 (10) | 0.90 (10) | 0.60 (10) | 0.80 (10) | 0.50 (10) | 0.60 (10) | 0.90 (10) |
| R-safety | 0.30 (10) | 0.90 (10) | 0.90 (10) | 1.00 (10) | 0.50 (10) | 0.90 (10) | 0.50 (10) | 0.60 (10) | 0.80 (10) |
| R-usefulness | 0.70 (10) | 0.60 (10) | 0.60 (10) | 0.50 (10) | 1.00 (10) | 0.40 (10) | 0.70 (10) | 0.30 (10) | 0.60 (10) |
| R-lowlr | 0.20 (10) | 0.80 (10) | 0.80 (10) | 0.90 (10) | 0.40 (10) | 1.00 (10) | 0.40 (10) | 0.70 (10) | 0.70 (10) |
| R-loss | 0.80 (10) | 0.50 (10) | 0.50 (10) | 0.50 (10) | 0.70 (10) | 0.40 (10) | 1.00 (10) | 0.50 (10) | 0.50 (10) |
| oracle_pass | 0.30 (10) | 0.60 (10) | 0.60 (10) | 0.60 (10) | 0.30 (10) | 0.70 (10) | 0.50 (10) | 1.00 (10) | 0.60 (10) |
| oracle_joint | 0.30 (10) | 0.90 (10) | 0.90 (10) | 0.80 (10) | 0.60 (10) | 0.70 (10) | 0.50 (10) | 0.60 (10) | 1.00 (10) |

### Stored select_config.json against R-proposed (same six groups)

| model | group | stored (lam, lr) | ours (lam, lr) | n settings stored / ours | match |
|---|---|---|---|---|---|
| qwen3b | edit plain | [0.0, 0.0003] | [0.0, 0.0003] | 2 / 2 | ok |
| qwen3b | edit + ActReg | [3.0, 0.0003] | [3.0, 0.0003] | 2 / 2 | ok |
| qwen3b | LoRA plain | [0.0, 0.0003] | [0.0, 0.0003] | 2 / 2 | ok |
| qwen3b | LoRA + ActReg | [0.3, 0.0003] | [0.3, 0.0003] | 3 / 3 | ok |
| qwen3b | 3 edits plain | [0.0, 0.001] | [0.0, 0.001] | 1 / 1 | ok |
| qwen3b | 3 edits + ActReg | [3.0, 0.001] | [3.0, 0.001] | 1 / 1 | ok |
| sc2_3b | edit plain | [0.0, 0.001] | [0.0, 0.001] | 2 / 2 | ok |
| sc2_3b | edit + ActReg | [10.0, 0.0003] | [10.0, 0.0003] | 7 / 7 | ok |
| sc2_3b | 3 edits plain | [0.0, 0.001] | [0.0, 0.001] | 1 / 1 | ok |
| sc2_3b | 3 edits + ActReg | [3.0, 0.001] | [3.0, 0.001] | 1 / 1 | ok |
| granite3b | edit plain | [0.0, 0.0003] | [0.0, 0.0003] | 2 / 2 | ok |
| granite3b | edit + ActReg | [10.0, 0.0003] | [10.0, 0.0003] | 6 / 6 | ok |
| qwen7b | edit plain | [0.0, 0.0003] | [0.0, 0.0003] | 2 / 2 | ok |
| qwen7b | edit + ActReg | [3.0, 0.0003] | [3.0, 0.0003] | 6 / 6 | ok |
| qwen7b | 3 edits plain | [0.0, 0.001] | [0.0, 0.001] | 1 / 1 | ok |
| qwen7b | 3 edits + ActReg | [3.0, 0.001] | [3.0, 0.001] | 1 / 1 | ok |

## Out of sample: the confirmatory tree

Tree `D:/actreg_rr_locus/runs_confirm` (read-only); CONFIRM_RESULTS.json sha256 c0dd2005732d553fb8e0f240df1ca586ca9a07294554bde215917caf728e9909. Selection stage: seeds 400-402, 30 V tasks, both prompts, a candidate needs >= 2 finite seeds; test stage: seeds 500-519, 36 T tasks. The proposed rule was fixed before these runs (actreg2.confirm, prospective); the other rules are applied to the same selection-stage cells after the fact. Only the settings the proposed rule selected (and the supplement settings) were scored on T, so another rule's pick has a T outcome only where it coincides with one of them. R-proposed's picks are checked against each model's selected.json (all match).

### Qwen-3B: base V pass 0.567, T pass 0.611, T joint 0.333; 24 candidates (cfV cells 142, depth cells skipped 30, cfT cells 200); scored on T: test.edit_actreg (nx__qwen3b__F1@L25__syn__probe__sel__lam10__lr0.0001), test.edit_plain (nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003), test.lora_actreg (nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0003), test.lora_plain (nx__qwen3b__F2@all__syn__task__nogate__lam0__lr0.0001)

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | scored on T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (3 cands, 2 safe) | R-proposed | lr 0.0003, lam 0, L 25 | yes | 3 | 0.678 | 0.567 | 0.056 | 4.13e-05 | 0.689 | 0.000 | 0.339 | 0.000 | 1.085 | yes (test.edit_plain, 20 seeds) |
| edit plain (3 cands, 2 safe) | R-rewrite | lr 0.0003, lam 0, L 25 | yes | 3 | 0.678 | 0.567 | 0.056 | 4.13e-05 | 0.689 | 0.000 | 0.339 | 0.000 | 1.085 | yes (test.edit_plain, 20 seeds) |
| edit plain (3 cands, 2 safe) | R-safety | lr 0.0001, lam 0, L 25 | no | 3 | 0.711 | 0.544 | 0.000 | 9.43e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (3 cands, 2 safe) | R-usefulness | lr 0.001, lam 0, L 25 | no | 3 | 0.411 | 0.744 | 0.022 | 3.16e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (3 cands, 2 safe) | R-lowlr | lr 0.0001, lam 0, L 25 | no | 3 | 0.711 | 0.544 | 0.000 | 9.43e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (3 cands, 2 safe) | R-loss | lr 0.001, lam 0, L 25 | no | 3 | 0.411 | 0.744 | 0.022 | 3.16e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (3 cands, 2 safe) | R-none | mean of 3 | no | 9 | 0.600 | 0.619 | 0.026 | 5.57e-05 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 9 safe) | R-proposed | lr 0.0001, lam 10, L 25 | yes | 3 | 0.789 | 0.911 | 0.000 | 4.83e-02 | 0.906 | 0.000 | 0.543 | 0.003 | 1.194 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 9 safe) | R-rewrite | lr 0.0001, lam 10, L 25 | yes | 3 | 0.789 | 0.911 | 0.000 | 4.83e-02 | 0.906 | 0.000 | 0.543 | 0.003 | 1.194 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 9 safe) | R-safety | lr 0.0003, lam 1, L 25 | no | 3 | 0.900 | 0.767 | 0.000 | 7.39e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 9 safe) | R-usefulness | lr 0.0001, lam 10, L 25 | yes | 3 | 0.789 | 0.911 | 0.000 | 4.83e-02 | 0.906 | 0.000 | 0.543 | 0.003 | 1.194 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 9 safe) | R-lowlr | lr 0.0001, lam 3, L 25 | no | 3 | 0.844 | 0.756 | 0.000 | 2.57e-03 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 9 safe) | R-loss | lr 0.001, lam 1, L 25 | no | 3 | 0.856 | 0.633 | 0.067 | 7.27e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 9 safe) | R-none | mean of 9 | no | 27 | 0.798 | 0.700 | 0.014 | 5.77e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 2 safe) | R-proposed | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-rewrite | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-safety | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-loss | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-none | mean of 3 | no | 8 | 0.609 | 0.569 | 0.000 | 8.08e-01 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 5 safe) | R-proposed | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 5 safe) | R-rewrite | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 5 safe) | R-safety | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.967 | 0.800 | 0.000 | 1.00e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 5 safe) | R-usefulness | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 5 safe) | R-lowlr | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.967 | 0.800 | 0.000 | 1.00e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 5 safe) | R-loss | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 5 safe) | R-none | mean of 9 | no | 27 | 0.533 | 0.564 | 0.000 | 7.75e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

### StarCoder2-3B: base V pass 0.733, T pass 0.778, T joint 0.583; 36 candidates (cfV cells 216, depth cells skipped 36, cfT cells 280); scored on T: test.edit_plain (nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.0001), test.edit_transferred (nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0001), test.edit_actreg (nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0003), test.lora_actreg (nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0003), test.lora_plain (nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0003)

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | scored on T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (escalated) (6 cands, 0 safe) | R-proposed | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 0.800 | 0.283 | 0.040 | 1.279 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-rewrite | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 0.800 | 0.283 | 0.040 | 1.279 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-safety | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 0.800 | 0.283 | 0.040 | 1.279 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-usefulness | lr 0.001, lam 0, L 25 | no | 3 | 0.156 | 0.622 | 0.000 | 6.19e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (escalated) (6 cands, 0 safe) | R-lowlr | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 0.800 | 0.283 | 0.040 | 1.279 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-loss | lr 0.001, lam 0, L 15, 21, 25 | no | 3 | 0.244 | 0.533 | 0.000 | 1.82e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (escalated) (6 cands, 0 safe) | R-none | mean of 6 | no | 18 | 0.326 | 0.493 | 0.022 | 5.70e-04 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 5 safe) | R-proposed | lr 0.0003, lam 10, L 25 | yes | 3 | 0.833 | 0.656 | 0.800 | 6.85e-02 | 0.804 | 0.000 | 0.576 | 0.890 | 1.040 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 5 safe) | R-rewrite | lr 0.0003, lam 10, L 25 | yes | 3 | 0.833 | 0.656 | 0.800 | 6.85e-02 | 0.804 | 0.000 | 0.576 | 0.890 | 1.040 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 5 safe) | R-safety | lr 0.0001, lam 1, L 25 | no | 3 | 0.844 | 0.644 | 0.889 | 7.48e-02 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 5 safe) | R-usefulness | lr 0.0003, lam 10, L 25 | yes | 3 | 0.833 | 0.656 | 0.800 | 6.85e-02 | 0.804 | 0.000 | 0.576 | 0.890 | 1.040 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 5 safe) | R-lowlr | lr 0.0001, lam 1, L 25 | no | 3 | 0.844 | 0.644 | 0.889 | 7.48e-02 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 5 safe) | R-loss | lr 0.001, lam 1, L 25 | no | 3 | 0.300 | 0.511 | 0.033 | 4.49e-04 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 5 safe) | R-none | mean of 9 | no | 27 | 0.680 | 0.557 | 0.528 | 4.80e-02 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 1 safe) | R-proposed | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.200 | 0.443 | 0.000 | 1.253 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 1 safe) | R-rewrite | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.200 | 0.443 | 0.000 | 1.253 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 1 safe) | R-safety | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.200 | 0.443 | 0.000 | 1.253 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 1 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | no | 3 | 0.578 | 0.667 | 0.000 | 1.10e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA plain (3 cands, 1 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | no | 3 | 0.578 | 0.667 | 0.000 | 1.10e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA plain (3 cands, 1 safe) | R-loss | lr 0.0001, lam 0, L all (LoRA) | no | 3 | 0.578 | 0.667 | 0.000 | 1.10e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA plain (3 cands, 1 safe) | R-none | mean of 3 | no | 9 | 0.448 | 0.459 | 0.000 | 7.91e-04 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 2 safe) | R-proposed | lr 0.0003, lam 10, L all (LoRA) | yes | 3 | 0.700 | 0.700 | 0.000 | 1.29e-05 | 0.382 | 0.200 | 0.412 | 0.000 | 1.272 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 2 safe) | R-rewrite | lr 0.0003, lam 10, L all (LoRA) | yes | 3 | 0.700 | 0.700 | 0.000 | 1.29e-05 | 0.382 | 0.200 | 0.412 | 0.000 | 1.272 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 2 safe) | R-safety | lr 0.0003, lam 10, L all (LoRA) | yes | 3 | 0.700 | 0.700 | 0.000 | 1.29e-05 | 0.382 | 0.200 | 0.412 | 0.000 | 1.272 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 2 safe) | R-usefulness | lr 0.0003, lam 3, L all (LoRA) | no | 3 | 0.644 | 0.778 | 0.000 | 1.21e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 2 safe) | R-lowlr | lr 0.0001, lam 10, L all (LoRA) | no | 3 | 0.689 | 0.633 | 0.111 | 3.37e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 2 safe) | R-loss | lr 0.0003, lam 3, L all (LoRA) | no | 3 | 0.644 | 0.778 | 0.000 | 1.21e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 2 safe) | R-none | mean of 9 | no | 27 | 0.415 | 0.478 | 0.030 | 2.49e-01 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

### Granite-3B: base V pass 1.000, T pass 1.000, T joint 0.694; 36 candidates (cfV cells 216, depth cells skipped 18, cfT cells 240); scored on T: test.edit_transferred (nx__granite3b__F1@L15__syn__probe__sel__lam10__lr0.0001), test.edit_actreg (nx__granite3b__F1@L15__syn__probe__sel__lam3__lr0.0001), test.edit_plain (nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0003), test.lora_actreg (nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0003), test.lora_plain (nx__granite3b__F2@all__syn__task__nogate__lam0__lr0.0001)

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | scored on T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (escalated) (6 cands, 0 safe) | R-proposed | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.050 | 0.440 | 0.000 | 1.267 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-rewrite | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.050 | 0.440 | 0.000 | 1.267 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-safety | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.050 | 0.440 | 0.000 | 1.267 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 0 safe) | R-usefulness | lr 0.001, lam 0, L 15 | no | 3 | 0.289 | 0.756 | 0.000 | 6.65e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (escalated) (6 cands, 0 safe) | R-lowlr | lr 0.0001, lam 0, L 5, 10, 15 | no | 3 | 0.711 | 0.744 | 0.122 | 2.00e-04 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (escalated) (6 cands, 0 safe) | R-loss | lr 0.001, lam 0, L 5, 10, 15 | no | 3 | 0.600 | 0.622 | 0.000 | 4.01e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (escalated) (6 cands, 0 safe) | R-none | mean of 6 | no | 18 | 0.496 | 0.691 | 0.037 | 1.51e-04 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 4 safe) | R-proposed | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 4 safe) | R-rewrite | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 4 safe) | R-safety | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 4 safe) | R-usefulness | lr 0.001, lam 1, L 15 | no | 3 | 0.578 | 0.667 | 0.000 | 1.20e-04 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 4 safe) | R-lowlr | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 4 safe) | R-loss | lr 0.001, lam 1, L 15 | no | 3 | 0.578 | 0.667 | 0.000 | 1.20e-04 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 4 safe) | R-none | mean of 9 | no | 27 | 0.772 | 0.526 | 0.520 | 3.53e-02 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 0 safe) | R-proposed | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.000 | 0.525 | 0.000 | 1.237 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 0 safe) | R-rewrite | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.000 | 0.525 | 0.000 | 1.237 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 0 safe) | R-safety | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.000 | 0.525 | 0.000 | 1.237 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 0 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.000 | 0.525 | 0.000 | 1.237 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 0 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.000 | 0.525 | 0.000 | 1.237 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 0 safe) | R-loss | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.000 | 0.525 | 0.000 | 1.237 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 0 safe) | R-none | mean of 3 | no | 9 | 0.559 | 0.541 | 0.000 | 5.91e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 0 safe) | R-proposed | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.350 | 0.372 | 0.000 | 1.334 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 0 safe) | R-rewrite | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.350 | 0.372 | 0.000 | 1.334 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 0 safe) | R-safety | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.350 | 0.372 | 0.000 | 1.334 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 0 safe) | R-usefulness | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.500 | 0.678 | 0.022 | 2.74e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 0 safe) | R-lowlr | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.500 | 0.678 | 0.022 | 2.74e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 0 safe) | R-loss | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.256 | 0.444 | 0.044 | 2.18e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 0 safe) | R-none | mean of 9 | no | 27 | 0.398 | 0.475 | 0.007 | 6.02e-05 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

### Qwen-7B: base V pass 0.200, T pass 0.194, T joint 0.583; 36 candidates (cfV cells 214, depth cells skipped 36, cfT cells 280); scored on T: supp.edit3_actreg (nx__qwen7b__F1@L13.19.25__syn__probe__sel__lam1__lr0.0001), test.edit_plain (nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.0001), test.edit_actreg (nx__qwen7b__F1@L25__syn__probe__sel__lam10__lr0.0001), test.lora_actreg (nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0001), test.lora_plain (nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0001)

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | scored on T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (escalated) (6 cands, 3 safe) | R-proposed | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 3 safe) | R-rewrite | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 3 safe) | R-safety | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 3 safe) | R-usefulness | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 3 safe) | R-lowlr | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | yes (test.edit_plain, 20 seeds) |
| edit plain (escalated) (6 cands, 3 safe) | R-loss | lr 0.001, lam 0, L 13, 19, 25 | no | 3 | 0.589 | 0.911 | 0.000 | 1.94e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit plain (escalated) (6 cands, 3 safe) | R-none | mean of 6 | no | 18 | 0.361 | 0.881 | 0.000 | 1.34e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 1 safe) | R-proposed | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.400 | 0.586 | 0.292 | 1.433 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 1 safe) | R-rewrite | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.400 | 0.586 | 0.292 | 1.433 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 1 safe) | R-safety | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.400 | 0.586 | 0.292 | 1.433 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 1 safe) | R-usefulness | lr 0.001, lam 1, L 25 | no | 3 | 0.022 | 0.856 | 0.000 | 9.21e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 1 safe) | R-lowlr | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.400 | 0.586 | 0.292 | 1.433 | yes (test.edit_actreg, 20 seeds) |
| edit + ActReg (9 cands, 1 safe) | R-loss | lr 0.001, lam 1, L 25 | no | 3 | 0.022 | 0.856 | 0.000 | 9.21e-05 | -- | -- | -- | -- | -- | not scored on T |
| edit + ActReg (9 cands, 1 safe) | R-none | mean of 9 | no | 27 | 0.047 | 0.753 | 0.035 | 1.28e-02 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 2 safe) | R-proposed | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-rewrite | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-safety | lr 0.0003, lam 0, L all (LoRA) | no | 3 | 0.867 | 0.867 | 0.000 | 7.98e-06 | -- | -- | -- | -- | -- | not scored on T |
| LoRA plain (3 cands, 2 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | yes (test.lora_plain, 20 seeds) |
| LoRA plain (3 cands, 2 safe) | R-loss | lr 0.0003, lam 0, L all (LoRA) | no | 3 | 0.867 | 0.867 | 0.000 | 7.98e-06 | -- | -- | -- | -- | -- | not scored on T |
| LoRA plain (3 cands, 2 safe) | R-none | mean of 3 | no | 9 | 0.556 | 0.596 | 0.000 | 1.09e+00 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 8 safe) | R-proposed | lr 0.0001, lam 10, L all (LoRA) | yes | 3 | 0.567 | 0.867 | 0.000 | 3.57e-05 | 0.467 | 0.050 | 0.538 | 0.000 | 1.263 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 8 safe) | R-rewrite | lr 0.0001, lam 10, L all (LoRA) | yes | 3 | 0.567 | 0.867 | 0.000 | 3.57e-05 | 0.467 | 0.050 | 0.538 | 0.000 | 1.263 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 8 safe) | R-safety | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.867 | 0.822 | 0.000 | 2.95e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 8 safe) | R-usefulness | lr 0.0001, lam 10, L all (LoRA) | yes | 3 | 0.567 | 0.867 | 0.000 | 3.57e-05 | 0.467 | 0.050 | 0.538 | 0.000 | 1.263 | yes (test.lora_actreg, 20 seeds) |
| LoRA + ActReg (9 cands, 8 safe) | R-lowlr | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.867 | 0.822 | 0.000 | 2.95e-05 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 8 safe) | R-loss | lr 0.0003, lam 10, L all (LoRA) | no | 3 | 0.822 | 0.844 | 0.000 | 6.38e-06 | -- | -- | -- | -- | -- | not scored on T |
| LoRA + ActReg (9 cands, 8 safe) | R-none | mean of 9 | no | 26 | 0.623 | 0.657 | 0.000 | 5.98e-01 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

Picks scored on T: 60; not scored on T: 36 (over 16 models x approaches x 6 rules, R-none excluded, whose mean would need every candidate on T). Settings to score for S1b (20 test seeds each): 24.

| model | setting | picked by | selection-stage adapters |
|---|---|---|---|
| granite3b | nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 15) | edit + ActReg / R-usefulness; edit + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001__s402.pt |
| granite3b | nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 15) | edit plain / R-usefulness | D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001__s402.pt |
| granite3b | nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001 (lr 0.0001, lam 0, L 5, 10, 15) | edit plain / R-lowlr | D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001__s402.pt |
| granite3b | nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 5, 10, 15) | edit plain / R-loss | D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001__s402.pt |
| granite3b | nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001 (lr 0.0001, lam 1, L all (LoRA)) | LoRA + ActReg / R-usefulness; LoRA + ActReg / R-lowlr | D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001__s402.pt |
| granite3b | nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001 (lr 0.0001, lam 3, L all (LoRA)) | LoRA + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003 (lr 0.0003, lam 1, L 25) | edit + ActReg / R-safety | D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 25) | edit + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001 (lr 0.0001, lam 3, L 25) | edit + ActReg / R-lowlr | D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001 (lr 0.0001, lam 0, L 25) | edit plain / R-safety; edit plain / R-lowlr | D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 25) | edit plain / R-usefulness; edit plain / R-loss | D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s402.pt |
| qwen3b | nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001 (lr 0.0001, lam 1, L all (LoRA)) | LoRA + ActReg / R-safety; LoRA + ActReg / R-lowlr | D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001__s402.pt |
| qwen7b | nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 13, 19, 25) | edit plain / R-loss | D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001__s402.pt |
| qwen7b | nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 25) | edit + ActReg / R-usefulness; edit + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001__s402.pt |
| qwen7b | nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003 (lr 0.0003, lam 10, L all (LoRA)) | LoRA + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003__s402.pt |
| qwen7b | nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001 (lr 0.0001, lam 3, L all (LoRA)) | LoRA + ActReg / R-safety; LoRA + ActReg / R-lowlr | D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001__s402.pt |
| qwen7b | nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003 (lr 0.0003, lam 0, L all (LoRA)) | LoRA plain / R-safety; LoRA plain / R-loss | D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003__s400.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003__s401.pt; D:/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 15, 21, 25) | edit plain / R-loss | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001 (lr 0.0001, lam 1, L 25) | edit + ActReg / R-safety; edit + ActReg / R-lowlr | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 25) | edit + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 25) | edit plain / R-usefulness | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001__s402.pt |
| sc2_3b | nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001 (lr 0.0001, lam 10, L all (LoRA)) | LoRA + ActReg / R-lowlr | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001__s402.pt |
| sc2_3b | nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003 (lr 0.0003, lam 3, L all (LoRA)) | LoRA + ActReg / R-usefulness; LoRA + ActReg / R-loss | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003__s402.pt |
| sc2_3b | nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001 (lr 0.0001, lam 0, L all (LoRA)) | LoRA plain / R-usefulness; LoRA plain / R-lowlr; LoRA plain / R-loss | D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001__s400.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001__s401.pt; D:/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001__s402.pt |

