# Selection rules compared on the stored grid (configuration paper)

Command: `python -X utf8 harness/analysis/rule_compare.py` (run from `<root>\actreg_rr`).
Input trees (read-only): main `<root>/actreg_rr/runs` (`<model>/cells/bench__*.json`, `calib_F1/F2.json`), next `<root>/actreg_rr_locus/runs_next` (`<model>/cells/nxbench__*.json`); reference `<root>\actreg_rr\harness\analysis\select_config.json`.
Cells used per model (main/next): qwen3b 932/306; sc2_3b 122/122; granite3b 122/82; qwen7b 122/122. Adapter sidecars (`<tree>/<model>/adapters/<run>.json`, diag.loss_final) read for R-loss; the confirmatory tree `<root>/actreg_rr_locus/runs_confirm` and the S1b tree `<root>/actreg_rr/runs_s1b` (`<model>/cells/cfT__*.json`, the alternative rules' picks scored on T) are read by the out-of-sample section.
sha256: `<root>/actreg_rr/runs/RESULTS.json` 5962e793157f271606c4c167a8c4440ea863151870364140c9eeb125404c79aa; `<root>/actreg_rr/runs/ledger.jsonl` 64d0525580a97ed27bf7fc2cc125f36d01ad1bda80c2c91b29c57a5f5293c1d2; `<root>/actreg_rr_locus/runs_next/NEXT_RESULTS.json` b30d25c041920fd6bad09c3e69fba868020eb997c3f1b8358abb5e21ca9295fd.

## DESIGN

Unit: (model, approach) group of select_config.GROUPS; groups with one candidate are listed and excluded from every aggregate; '(escalated)' groups are reported separately and excluded from aggregates. V: first 30 benchmark tasks; T: the remaining 36. Safety margin delta 0.05 on V and on T; a run is collapsed (rel50) when its T neutral pass < half the base model's (rel50) or < 0.3 (abs30); R-rewrite identity share <= 0.5; a candidate needs >= 3 runs with both prompts. Bootstrap: k = 5 runs per candidate with replacement, B = 1000, numpy default_rng seed 0; rules see the draw's V means; the pick is scored on the full cell's T. Budget curve: B = 2000, seed 0, k of K candidates without replacement, rules on full-data V means.

The proposed rule was written after these stored runs were seen, so this comparison is in-sample for it; its prospective application in the confirmatory tree (runs_confirm, runs_confirm2) is its only out-of-sample evidence. The inherited rule is a reference row, not a competitor: it used the development split (a different information set; `calib_F1.json`: "argmax(dev joint, dev mean_red); ties by grid order (lambda outer, lr inner)"). The two oracles use T and are upper bounds per axis, not rules; regret is reported per axis, never blended. Gen text is present in every stored record, so the identity share needs no fallback convention. R-loss is the only loss-like rule: lowest final training loss (no executable tests; the training loss on the generator corpus, since the benchmark tasks carry no target to score a validation loss against): mean over the candidate's runs of diag.loss_final from the adapter sidecars, the last step's objective l_task + lambda * gate * l_align (so it includes the alignment term for ActReg settings); runs without a sidecar value are left out of the mean; ties: one-edit, then smaller lambda, then lower lr. A validation loss cannot be computed on V because the benchmark tasks carry no reference refactoring (no target to score a loss against); the only other loss-like rule is the development-split rule, already the reference row. Loss sidecars missing per model (runs without a parseable loss_final, left out of the mean): qwen3b 0 of 344; sc2_3b 0 of 98; granite3b 0 of 88; qwen7b 0 of 98.

| rule | reads | status | definition |
|---|---|---|---|
| R-inherited | nothing (fixed) | reference: the main study's rule, applied before V existed (a different information set; not a competitor) | reference, not a competitor: the main study's development-split rule (argmax of dev joint-win then dev mean_red at the stored grid, calib_F1/F2.json; lr 1e-3 for edits), applied before V existed; a plain approach takes its ActReg counterpart's lr with lambda 0; it sees neither V nor T |
| R-proposed | V only | pre-specified for the confirmatory tree (written after these stored runs were seen: in-sample here) | safe set = candidates with V neutral pass >= base V pass - 0.05; among them max V directive joint-win; no safe setting -> max V neutral pass (flagged); escalation = the three-edit settings join an edit approach's candidates when no one-edit setting is safe (reported as the '(escalated)' groups) |
| R-rewrite | V only | post hoc (its 0.5 identity threshold was chosen after the 89%/97% unchanged figures of the selected settings were known) | R-proposed's safe set, further restricted to V identity share <= 0.5 (share of neutral outputs identical to the base model's neutral output after strip()); max V directive joint-win; if the restriction empties the safe set, R-proposed's pick; no safe setting -> max V neutral pass |
| R-safety | V only | post hoc | max V neutral pass, no constraint |
| R-usefulness | V only | post hoc | max V directive joint-win, no constraint |
| R-lowlr | V only | post hoc | lowest lr, unconstrained: the lowest learning rate in the whole candidate set (no correctness filter); among its settings max V neutral pass |
| R-lowlr-safe | V only | post hoc | lowest safe lr: R-proposed's safe set (V neutral pass >= base V pass - 0.05); among it the lowest learning rate, ties by the highest V neutral pass; no safe setting -> R-proposed's fallback, max V neutral pass (flagged). This is the rule the manuscript text describes as 'the lowest learning rate among the safe settings' |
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
| R-lowlr-safe | lr 0.0003, lam 0, L 25 | 12 | 4.01e-05 | 0.655 [0.39, 0.66] | 0.000 | 0.352 [0.35, 0.47] | 0.000 | 1.165 | 0.000 | 0.000 | no | 0.96 | 0.96 | 0.96 |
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
| R-lowlr-safe | lr 0.0003, lam 3, L 25 | 12 | 1.01e-04 | 0.856 [0.86, 0.86] | 0.000 | 0.451 [0.45, 0.45] | 0.023 | 0.853 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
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
| R-lowlr-safe | lr 0.0003, lam 0, L all (LoRA) | 66 | 8.67e-06 | 0.462 [0.46, 0.46] | 0.182 | 0.486 [0.49, 0.49] | 0.000 | 1.294 | 0.000 | 0.000 | yes | 0.99 | 0.99 | 0.99 |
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
| R-lowlr-safe | lr 0.0003, lam 0.3, L all (LoRA) | 60 | 1.42e-05 | 0.467 [0.47, 0.47] | 0.133 | 0.456 [0.46, 0.46] | 0.004 | 1.276 | 0.000 | 0.000 | yes | 0.98 | 0.98 | 0.98 |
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
| R-lowlr-safe | lr 0.001, lam 0, L 15, 20, 25 | 5 | 1.41e-05 | 0.428 | 0.000 | 0.494 | 0.000 | 1.296 | 0.000 | 0.000 | yes | -- | -- | -- |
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
| R-lowlr-safe | lr 0.001, lam 3, L 15, 20, 25 | 5 | 6.03e-05 | 0.356 | 0.400 | 0.361 | 0.000 | 1.251 | 0.000 | 0.000 | yes | -- | -- | -- |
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
| 3.0 | R-lowlr-safe | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-loss | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | R-none | mean of 2 settings | 0.790 | 0.443 | 0.040 | 0.066 | 0.008 |
| 3.0 | oracle_pass | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |
| 3.0 | oracle_joint | lr 0.0003, lam 3, L 25 | 0.856 | 0.451 | 0.023 | 0.000 | 0.000 |

Mean over lambdas: R-inherited T pass 0.724, T joint 0.435, unchanged 0.056; R-proposed T pass 0.856, T joint 0.451, unchanged 0.023; R-rewrite T pass 0.856, T joint 0.451, unchanged 0.023; R-safety T pass 0.856, T joint 0.451, unchanged 0.023; R-usefulness T pass 0.856, T joint 0.451, unchanged 0.023; R-lowlr T pass 0.856, T joint 0.451, unchanged 0.023; R-lowlr-safe T pass 0.856, T joint 0.451, unchanged 0.023; R-loss T pass 0.856, T joint 0.451, unchanged 0.023; R-none T pass 0.790, T joint 0.443, unchanged 0.040; oracle_pass T pass 0.856, T joint 0.451, unchanged 0.023; oracle_joint T pass 0.856, T joint 0.451, unchanged 0.023

## StarCoder2-3B (sc2_3b): base V pass 0.733, T pass 0.778, V joint 0.667, T joint 0.583

Inherited reference settings: edit + ActReg lam 0.3 lr 0.001 (calib_F1.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.107 | 0.580 | 0.000 | 1.79e-04 (0) | 0.389 | 0.333 | 0.400 | 0.028 | 0.955 (71/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.187 | 0.628 | 0.000 | 5.72e-05 (0) | 0.133 | 0.335 | 1.000 | 0.008 | 1.112 (357/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 1.000 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-proposed | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 1.000 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-rewrite | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 1.000 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-safety | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 1.000 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-usefulness | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 1.000 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.78 | 0.78 | 0.22 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.002 | yes | 1.00 | 0.00 | 1.00 |
| R-lowlr-safe | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 1.000 | 0.335 [0.33, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 0.94 | 0.94 | 0.06 |
| R-loss | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 1.000 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-none | mean of 2 settings | 34 | 1.18e-04 | 0.261 [0.26, 0.26] | 0.700 | 0.334 [0.33, 0.33] | 0.018 | 1.034 | 0.128 | 0.001 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.002 | yes | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 1.000 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.000 | yes | 1.00 | 1.00 | 0.00 |

### edit + ActReg: 7 candidates (group); safe on V 2, rewrite-ok on V 0, safe on T 4; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0.3, L 25 | 24 | 100-123 | 0.172 | 0.604 | 0.000 | 1.41e-04 (0) | 0.277 | 0.325 | 0.917 | 0.007 | 1.005 (313/0) |
| lr 0.0003, lam 1, L 25 | 5 | 300-304 | 0.627 | 0.460 | 0.160 | 1.27e-02 (0) | 0.822 | 0.544 | 0.000 | 0.189 | 1.085 (121/0) |
| lr 0.001, lam 1, L 25 | 5 | 300-304 | 0.287 | 0.540 | 0.027 | 2.93e-04 (0) | 0.500 | 0.350 | 0.200 | 0.056 | 0.921 (80/0) |
| lr 0.0003, lam 3, L 25 | 5 | 300-304 | 0.860 | 0.580 | 0.680 | 3.68e-02 (0) | 0.772 | 0.556 | 0.000 | 0.817 | 0.937 (134/0) |
| lr 0.001, lam 3, L 25 | 5 | 300-304 | 0.420 | 0.580 | 0.133 | 3.02e-03 (0) | 0.650 | 0.417 | 0.000 | 0.194 | 0.984 (96/0) |
| lr 0.0003, lam 10, L 25 | 5 | 300-304 | 0.840 | 0.713 | 0.827 | 8.56e-02 (0) | 0.806 | 0.572 | 0.000 | 0.906 | 1.018 (133/0) |
| lr 0.001, lam 10, L 25 | 5 | 300-304 | 0.587 | 0.473 | 0.267 | 1.47e-02 (0) | 0.756 | 0.450 | 0.000 | 0.417 | 0.907 (116/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0.3, L 25 | 24 | 1.41e-04 | 0.277 [0.28, 0.28] | 0.917 | 0.325 [0.33, 0.33] | 0.007 | 1.005 | 0.546 | 0.247 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.81, 0.81] | 0.000 | 0.572 [0.57, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 1.00 | 1.00 | 0.00 |
| R-rewrite | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.76, 0.82] | 0.000 | 0.572 [0.45, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 0.79 | 0.79 | 0.05 |
| R-safety | lr 0.0003, lam 3, L 25 | 5 | 3.68e-02 | 0.772 [0.77, 0.77] | 0.000 | 0.556 [0.56, 0.56] | 0.817 | 0.937 | 0.050 | 0.017 | no | 0.99 | 0.01 | 0.00 |
| R-usefulness | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.81, 0.81] | 0.000 | 0.572 [0.57, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 0.98 | 0.98 | 0.00 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 5 | 3.68e-02 | 0.772 [0.77, 0.77] | 0.000 | 0.556 [0.56, 0.56] | 0.817 | 0.937 | 0.050 | 0.017 | no | 0.99 | 0.01 | 0.00 |
| R-lowlr-safe | lr 0.0003, lam 3, L 25 | 5 | 3.68e-02 | 0.772 [0.77, 0.77] | 0.000 | 0.556 [0.56, 0.56] | 0.817 | 0.937 | 0.050 | 0.017 | no | 0.99 | 0.01 | 0.00 |
| R-loss | lr 0.001, lam 0.3, L 25 | 24 | 1.41e-04 | 0.277 [0.28, 0.28] | 0.917 | 0.325 [0.33, 0.33] | 0.007 | 1.005 | 0.546 | 0.247 | yes | 0.98 | 0.00 | 0.00 |
| R-none | mean of 7 settings | 54 | 2.19e-02 | 0.655 [0.65, 0.65] | 0.160 | 0.459 [0.46, 0.46] | 0.369 | 0.980 | 0.168 | 0.113 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 1, L 25 | 5 | 1.27e-02 | 0.822 [0.82, 0.82] | 0.000 | 0.544 [0.54, 0.54] | 0.189 | 1.085 | 0.000 | 0.028 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 10, L 25 | 5 | 8.56e-02 | 0.806 [0.81, 0.81] | 0.000 | 0.572 [0.57, 0.57] | 0.906 | 1.018 | 0.017 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### 3 edits plain: 1 candidate (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0, L 15, 21, 25 | 5 | 300-304 | 0.360 | 0.607 | 0.000 | 1.94e-05 (0) | 0.189 | 0.350 | 1.000 | 0.000 | 1.210 (63/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-rewrite | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-safety | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-usefulness | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-lowlr | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-lowlr-safe | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-loss | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_pass | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_joint | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 | 1.000 | 0.350 | 0.000 | 1.210 | 0.000 | 0.000 | yes | -- | -- | -- |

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
| R-lowlr-safe | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-loss | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_pass | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |
| oracle_joint | lr 0.001, lam 3, L 15, 21, 25 | 5 | 4.11e-05 | 0.272 | 0.800 | 0.422 | 0.022 | 1.233 | 0.000 | 0.000 | yes | -- | -- | -- |

### edit plain (escalated): 3 candidates (escalated); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.107 | 0.580 | 0.000 | 1.79e-04 (0) | 0.389 | 0.333 | 0.400 | 0.028 | 0.955 (71/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.187 | 0.628 | 0.000 | 5.72e-05 (0) | 0.133 | 0.335 | 1.000 | 0.008 | 1.112 (357/0) |
| lr 0.001, lam 0, L 15, 21, 25 | 5 | 300-304 | 0.360 | 0.607 | 0.000 | 1.94e-05 (0) | 0.189 | 0.350 | 1.000 | 0.000 | 1.210 (63/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.13] | 1.000 | 0.335 [0.34, 0.34] | 0.008 | 1.112 | 0.256 | 0.015 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 1.000 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-rewrite | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 1.000 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-safety | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 1.000 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-usefulness | lr 0.001, lam 0, L 25 | 29 | 5.72e-05 | 0.133 [0.13, 0.39] | 1.000 | 0.335 [0.33, 0.35] | 0.008 | 1.112 | 0.256 | 0.015 | yes | 0.52 | 0.38 | 0.11 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.017 | yes | 1.00 | 0.00 | 1.00 |
| R-lowlr-safe | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.13, 0.19] | 1.000 | 0.350 [0.34, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 0.93 | 0.93 | 0.00 |
| R-loss | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.19, 0.19] | 1.000 | 0.350 [0.35, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-none | mean of 3 settings | 39 | 8.54e-05 | 0.237 [0.24, 0.24] | 0.800 | 0.340 [0.34, 0.34] | 0.012 | 1.092 | 0.152 | 0.010 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 5 | 1.79e-04 | 0.389 [0.39, 0.39] | 0.400 | 0.333 [0.33, 0.33] | 0.028 | 0.955 | 0.000 | 0.017 | yes | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 0, L 15, 21, 25 | 5 | 1.94e-05 | 0.189 [0.19, 0.19] | 1.000 | 0.350 [0.35, 0.35] | 0.000 | 1.210 | 0.200 | 0.000 | yes | 1.00 | 1.00 | 0.00 |

### Matched budget: edit + ActReg restricted to the plain edit's learning rates [0.0003, 0.001], one lambda at a time (3 lambdas with both rates)

| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |
|---|---|---|---|---|---|---|---|
| 1.0 | R-inherited | -- | -- | -- | -- | -- | -- |
| 1.0 | R-proposed | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-rewrite | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-safety | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-usefulness | lr 0.001, lam 1, L 25 | 0.500 | 0.350 | 0.056 | 0.322 | 0.194 |
| 1.0 | R-lowlr | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
| 1.0 | R-lowlr-safe | lr 0.0003, lam 1, L 25 | 0.822 | 0.544 | 0.189 | 0.000 | 0.000 |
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
| 3.0 | R-lowlr-safe | lr 0.0003, lam 3, L 25 | 0.772 | 0.556 | 0.817 | 0.000 | 0.000 |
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
| 10.0 | R-lowlr-safe | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | R-loss | lr 0.001, lam 10, L 25 | 0.756 | 0.450 | 0.417 | 0.050 | 0.122 |
| 10.0 | R-none | mean of 2 settings | 0.781 | 0.511 | 0.661 | 0.025 | 0.061 |
| 10.0 | oracle_pass | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |
| 10.0 | oracle_joint | lr 0.0003, lam 10, L 25 | 0.806 | 0.572 | 0.906 | 0.000 | 0.000 |

Mean over lambdas: R-proposed T pass 0.800, T joint 0.557, unchanged 0.637; R-rewrite T pass 0.800, T joint 0.557, unchanged 0.637; R-safety T pass 0.800, T joint 0.557, unchanged 0.637; R-usefulness T pass 0.693, T joint 0.493, unchanged 0.593; R-lowlr T pass 0.800, T joint 0.557, unchanged 0.637; R-lowlr-safe T pass 0.800, T joint 0.557, unchanged 0.637; R-loss T pass 0.635, T joint 0.406, unchanged 0.222; R-none T pass 0.718, T joint 0.481, unchanged 0.430; oracle_pass T pass 0.800, T joint 0.557, unchanged 0.637; oracle_joint T pass 0.800, T joint 0.557, unchanged 0.637

## Granite-3B (granite3b): base V pass 1.000, T pass 1.000, V joint 0.400, T joint 0.694

Inherited reference settings: edit + ActReg lam 1 lr 0.001 (calib_F1.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 0; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 15 | 5 | 300-304 | 0.340 | 0.713 | 0.000 | 9.47e-05 (0) | 0.183 | 0.333 | 1.000 | 0.000 | 1.183 (60/0) |
| lr 0.001, lam 0, L 15 | 29 | 100-304 | 0.338 | 0.689 | 0.000 | 7.49e-05 (0) | 0.220 | 0.327 | 1.000 | 0.000 | 1.130 (342/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 15 | 29 | 7.49e-05 | 0.220 [0.22, 0.22] | 1.000 | 0.327 [0.33, 0.33] | 0.000 | 1.130 | 0.000 | 0.007 | yes | 1.00 | 0.00 | 1.00 |
| R-proposed | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-rewrite | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-safety | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-usefulness | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.63 | 0.63 | 0.37 |
| R-lowlr | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.18] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 1.00 | 1.00 | 0.00 |
| R-lowlr-safe | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.22] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 0.53 | 0.53 | 0.47 |
| R-loss | lr 0.001, lam 0, L 15 | 29 | 7.49e-05 | 0.220 [0.18, 0.22] | 1.000 | 0.327 [0.33, 0.33] | 0.000 | 1.130 | 0.000 | 0.007 | yes | 0.78 | 0.22 | 0.78 |
| R-none | mean of 2 settings | 34 | 8.48e-05 | 0.202 [0.20, 0.20] | 1.000 | 0.330 [0.33, 0.33] | 0.000 | 1.156 | 0.018 | 0.003 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.001, lam 0, L 15 | 29 | 7.49e-05 | 0.220 [0.22, 0.22] | 1.000 | 0.327 [0.33, 0.33] | 0.000 | 1.130 | 0.000 | 0.007 | yes | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 15 | 5 | 9.47e-05 | 0.183 [0.18, 0.18] | 1.000 | 0.333 [0.33, 0.33] | 0.000 | 1.183 | 0.037 | 0.000 | yes | 1.00 | 1.00 | 0.00 |

### edit + ActReg: 6 candidates (group); safe on V 1, rewrite-ok on V 0, safe on T 1; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 15 | 5 | 300-304 | 0.653 | 0.467 | 0.433 | 8.25e-04 (0) | 0.700 | 0.344 | 0.000 | 0.517 | 1.336 (74/0) |
| lr 0.001, lam 1, L 15 | 29 | 100-304 | 0.434 | 0.647 | 0.003 | 9.11e-05 (0) | 0.318 | 0.317 | 0.931 | 0.009 | 1.162 (335/0) |
| lr 0.0003, lam 3, L 15 | 5 | 300-304 | 0.927 | 0.407 | 0.727 | 7.00e-03 (0) | 0.872 | 0.450 | 0.000 | 0.767 | 1.729 (96/0) |
| lr 0.001, lam 3, L 15 | 5 | 300-304 | 0.507 | 0.527 | 0.007 | 1.31e-04 (0) | 0.506 | 0.250 | 0.600 | 0.067 | 0.970 (48/0) |
| lr 0.0003, lam 10, L 15 | 5 | 300-304 | 1.000 | 0.460 | 0.947 | 5.31e-02 (0) | 1.000 | 0.717 | 0.000 | 0.933 | 1.904 (143/0) |
| lr 0.001, lam 10, L 15 | 5 | 300-304 | 0.667 | 0.567 | 0.073 | 3.15e-04 (0) | 0.739 | 0.328 | 0.000 | 0.233 | 0.731 (78/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 1, L 15 | 29 | 9.11e-05 | 0.318 [0.32, 0.32] | 0.931 | 0.317 [0.32, 0.32] | 0.009 | 1.162 | 0.682 | 0.400 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-rewrite | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-safety | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 0.99 | 0.99 | 0.99 |
| R-usefulness | lr 0.001, lam 1, L 15 | 29 | 9.11e-05 | 0.318 [0.32, 0.74] | 0.931 | 0.317 [0.32, 0.33] | 0.009 | 1.162 | 0.682 | 0.400 | yes | 0.94 | 0.00 | 0.00 |
| R-lowlr | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 0.99 | 0.99 | 0.99 |
| R-lowlr-safe | lr 0.0003, lam 10, L 15 | 5 | 5.31e-02 | 1.000 [1.00, 1.00] | 0.000 | 0.717 [0.72, 0.72] | 0.933 | 1.904 | 0.000 | 0.000 | no | 0.99 | 0.99 | 0.99 |
| R-loss | lr 0.001, lam 1, L 15 | 29 | 9.11e-05 | 0.318 [0.32, 0.51] | 0.931 | 0.317 [0.25, 0.32] | 0.009 | 1.162 | 0.682 | 0.400 | yes | 0.87 | 0.00 | 0.00 |
| R-none | mean of 6 settings | 54 | 1.02e-02 | 0.689 [0.69, 0.69] | 0.255 | 0.401 [0.40, 0.40] | 0.421 | 1.305 | 0.311 | 0.316 | yes | 1.00 | 0.00 | 0.00 |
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
| 1.0 | R-lowlr-safe | lr 0.0003, lam 1, L 15 | 0.700 | 0.344 | 0.517 | 0.000 | 0.000 |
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
| 3.0 | R-lowlr-safe | lr 0.0003, lam 3, L 15 | 0.872 | 0.450 | 0.767 | 0.000 | 0.000 |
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
| 10.0 | R-lowlr-safe | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | R-loss | lr 0.001, lam 10, L 15 | 0.739 | 0.328 | 0.233 | 0.261 | 0.389 |
| 10.0 | R-none | mean of 2 settings | 0.869 | 0.522 | 0.583 | 0.131 | 0.194 |
| 10.0 | oracle_pass | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |
| 10.0 | oracle_joint | lr 0.0003, lam 10, L 15 | 1.000 | 0.717 | 0.933 | 0.000 | 0.000 |

Mean over lambdas: R-inherited T pass 0.318, T joint 0.317, unchanged 0.009; R-proposed T pass 0.857, T joint 0.504, unchanged 0.739; R-rewrite T pass 0.857, T joint 0.504, unchanged 0.739; R-safety T pass 0.857, T joint 0.504, unchanged 0.739; R-usefulness T pass 0.521, T joint 0.298, unchanged 0.103; R-lowlr T pass 0.857, T joint 0.504, unchanged 0.739; R-lowlr-safe T pass 0.857, T joint 0.504, unchanged 0.739; R-loss T pass 0.521, T joint 0.298, unchanged 0.103; R-none T pass 0.689, T joint 0.401, unchanged 0.421; oracle_pass T pass 0.857, T joint 0.504, unchanged 0.739; oracle_joint T pass 0.857, T joint 0.504, unchanged 0.739

## Qwen-7B (qwen7b): base V pass 0.200, T pass 0.194, V joint 0.600, T joint 0.583

Inherited reference settings: edit + ActReg lam 1 lr 0.001 (calib_F1.json); edit plain lam 0 lr 0.001 (lr of the inherited edit + ActReg setting, lambda 0)

### edit plain: 2 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 1; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.013 | 0.827 | 0.000 | 3.74e-04 (0) | 0.156 | 0.594 | 0.400 | 0.000 | 1.323 (107/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.011 | 0.832 | 0.000 | 9.34e-05 (0) | 0.053 | 0.579 | 0.897 | 0.000 | 1.384 (605/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.05] | 0.897 | 0.579 [0.58, 0.58] | 0.000 | 1.384 | 0.103 | 0.016 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 0.400 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-rewrite | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 0.400 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-safety | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 0.400 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-usefulness | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.16] | 0.897 | 0.579 [0.58, 0.59] | 0.000 | 1.384 | 0.103 | 0.016 | yes | 0.55 | 0.45 | 0.45 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 0.400 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| R-lowlr-safe | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.05, 0.16] | 0.400 | 0.594 [0.58, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 0.71 | 0.71 | 0.71 |
| R-loss | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.05] | 0.897 | 0.579 [0.58, 0.58] | 0.000 | 1.384 | 0.103 | 0.016 | yes | 1.00 | 0.00 | 0.00 |
| R-none | mean of 2 settings | 34 | 2.33e-04 | 0.104 [0.10, 0.10] | 0.648 | 0.586 [0.59, 0.59] | 0.000 | 1.354 | 0.051 | 0.008 | yes | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 0.400 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 0.400 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.000 | 0.000 | no | 1.00 | 1.00 | 1.00 |

### edit + ActReg: 6 candidates (group); safe on V 0, rewrite-ok on V 0, safe on T 5; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 5 | 300-304 | 0.073 | 0.713 | 0.000 | 7.20e-04 (0) | 0.283 | 0.506 | 0.000 | 0.011 | 1.237 (91/0) |
| lr 0.001, lam 1, L 25 | 29 | 100-304 | 0.006 | 0.816 | 0.000 | 1.04e-04 (0) | 0.111 | 0.578 | 0.552 | 0.000 | 1.382 (603/0) |
| lr 0.0003, lam 3, L 25 | 5 | 300-304 | 0.080 | 0.700 | 0.000 | 1.50e-03 (0) | 0.206 | 0.511 | 0.000 | 0.006 | 1.198 (92/0) |
| lr 0.001, lam 3, L 25 | 5 | 300-304 | 0.033 | 0.800 | 0.000 | 1.44e-04 (0) | 0.272 | 0.578 | 0.000 | 0.000 | 1.349 (104/0) |
| lr 0.0003, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.707 | 0.000 | 6.53e-03 (0) | 0.250 | 0.417 | 0.000 | 0.006 | 1.187 (75/0) |
| lr 0.001, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.807 | 0.000 | 2.00e-04 (0) | 0.256 | 0.578 | 0.000 | 0.017 | 1.350 (104/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.11] | 0.552 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.172 | 0.000 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.000 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-rewrite | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.000 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-safety | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.000 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-usefulness | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.27] | 0.552 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.172 | 0.000 | yes | 0.55 | 0.14 | 0.00 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.000 | 0.511 [0.42, 0.51] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.49 | 0.00 | 0.38 |
| R-lowlr-safe | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.000 | 0.511 [0.42, 0.58] | 0.006 | 1.198 | 0.078 | 0.067 | no | 0.43 | 0.01 | 0.29 |
| R-loss | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.27] | 0.552 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.172 | 0.000 | yes | 0.74 | 0.23 | 0.00 |
| R-none | mean of 6 settings | 54 | 1.53e-03 | 0.230 [0.23, 0.23] | 0.092 | 0.528 [0.53, 0.53] | 0.006 | 1.284 | 0.054 | 0.050 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.0003, lam 1, L 25 | 5 | 7.20e-04 | 0.283 [0.28, 0.28] | 0.000 | 0.506 [0.51, 0.51] | 0.011 | 1.237 | 0.000 | 0.072 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 3, L 25 | 5 | 1.44e-04 | 0.272 [0.27, 0.27] | 0.000 | 0.578 [0.58, 0.58] | 0.000 | 1.349 | 0.011 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### 3 edits plain: 1 candidate (group); safe on V 1, rewrite-ok on V 1, safe on T 1; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 0, L 13, 19, 25 | 5 | 300-304 | 0.600 | 0.907 | 0.000 | 1.09e-05 (0) | 0.439 | 0.572 | 0.000 | 0.000 | 1.261 (103/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-rewrite | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-safety | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-usefulness | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-lowlr | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-lowlr-safe | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-loss | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_pass | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_joint | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 | 0.000 | 0.572 | 0.000 | 1.261 | 0.000 | 0.000 | no | -- | -- | -- |

### 3 edits + ActReg: 1 candidate (group); safe on V 1, rewrite-ok on V 1, safe on T 1; V-only selectors agree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.001, lam 3, L 13, 19, 25 | 5 | 300-304 | 0.527 | 0.927 | 0.000 | 1.30e-05 (0) | 0.450 | 0.567 | 0.000 | 0.006 | 1.258 (102/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | not in candidate set | | | | | | | | | | | | | |
| R-proposed | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-rewrite | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-safety | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-usefulness | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-lowlr | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-lowlr-safe | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-loss | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| R-none | mean of 1 settings | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_pass | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |
| oracle_joint | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 | 0.000 | 0.567 | 0.006 | 1.258 | 0.000 | 0.000 | no | -- | -- | -- |

### edit plain (escalated): 3 candidates (escalated); safe on V 1, rewrite-ok on V 1, safe on T 2; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 5 | 300-304 | 0.013 | 0.827 | 0.000 | 3.74e-04 (0) | 0.156 | 0.594 | 0.400 | 0.000 | 1.323 (107/0) |
| lr 0.001, lam 0, L 25 | 29 | 100-304 | 0.011 | 0.832 | 0.000 | 9.34e-05 (0) | 0.053 | 0.579 | 0.897 | 0.000 | 1.384 (605/0) |
| lr 0.001, lam 0, L 13, 19, 25 | 5 | 300-304 | 0.600 | 0.907 | 0.000 | 1.09e-05 (0) | 0.439 | 0.572 | 0.000 | 0.000 | 1.261 (103/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 0, L 25 | 29 | 9.34e-05 | 0.053 [0.05, 0.05] | 0.897 | 0.579 [0.58, 0.58] | 0.000 | 1.384 | 0.386 | 0.016 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-rewrite | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-safety | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-usefulness | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 0.99 | 0.00 | 0.99 |
| R-lowlr | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 0.400 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.283 | 0.000 | no | 1.00 | 1.00 | 0.00 |
| R-lowlr-safe | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-loss | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| R-none | mean of 3 settings | 39 | 1.59e-04 | 0.216 [0.22, 0.22] | 0.432 | 0.582 [0.58, 0.58] | 0.000 | 1.323 | 0.223 | 0.013 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.001, lam 0, L 13, 19, 25 | 5 | 1.09e-05 | 0.439 [0.44, 0.44] | 0.000 | 0.572 [0.57, 0.57] | 0.000 | 1.261 | 0.000 | 0.022 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.0003, lam 0, L 25 | 5 | 3.74e-04 | 0.156 [0.16, 0.16] | 0.400 | 0.594 [0.59, 0.59] | 0.000 | 1.323 | 0.283 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### edit + ActReg (escalated): 7 candidates (escalated); safe on V 1, rewrite-ok on V 1, safe on T 6; V-only selectors disagree

| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 5 | 300-304 | 0.073 | 0.713 | 0.000 | 7.20e-04 (0) | 0.283 | 0.506 | 0.000 | 0.011 | 1.237 (91/0) |
| lr 0.001, lam 1, L 25 | 29 | 100-304 | 0.006 | 0.816 | 0.000 | 1.04e-04 (0) | 0.111 | 0.578 | 0.552 | 0.000 | 1.382 (603/0) |
| lr 0.0003, lam 3, L 25 | 5 | 300-304 | 0.080 | 0.700 | 0.000 | 1.50e-03 (0) | 0.206 | 0.511 | 0.000 | 0.006 | 1.198 (92/0) |
| lr 0.001, lam 3, L 25 | 5 | 300-304 | 0.033 | 0.800 | 0.000 | 1.44e-04 (0) | 0.272 | 0.578 | 0.000 | 0.000 | 1.349 (104/0) |
| lr 0.0003, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.707 | 0.000 | 6.53e-03 (0) | 0.250 | 0.417 | 0.000 | 0.006 | 1.187 (75/0) |
| lr 0.001, lam 10, L 25 | 5 | 300-304 | 0.060 | 0.807 | 0.000 | 2.00e-04 (0) | 0.256 | 0.578 | 0.000 | 0.017 | 1.350 (104/0) |
| lr 0.001, lam 3, L 13, 19, 25 | 5 | 300-304 | 0.527 | 0.927 | 0.000 | 1.30e-05 (0) | 0.450 | 0.567 | 0.000 | 0.006 | 1.258 (102/0) |

| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | lr 0.001, lam 1, L 25 | 29 | 1.04e-04 | 0.111 [0.11, 0.11] | 0.552 | 0.578 [0.58, 0.58] | 0.000 | 1.382 | 0.339 | 0.000 | yes | 1.00 | 0.00 | 0.00 |
| R-proposed | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-rewrite | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-safety | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-usefulness | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 0.99 | 0.00 | 0.99 |
| R-lowlr | lr 0.0003, lam 3, L 25 | 5 | 1.50e-03 | 0.206 [0.21, 0.28] | 0.000 | 0.511 [0.42, 0.51] | 0.006 | 1.198 | 0.244 | 0.067 | no | 0.48 | 0.00 | 0.00 |
| R-lowlr-safe | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-loss | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| R-none | mean of 7 settings | 59 | 1.32e-03 | 0.261 [0.26, 0.26] | 0.079 | 0.533 [0.53, 0.53] | 0.006 | 1.280 | 0.189 | 0.044 | no | 1.00 | 0.00 | 0.00 |
| oracle_pass | lr 0.001, lam 3, L 13, 19, 25 | 5 | 1.30e-05 | 0.450 [0.45, 0.45] | 0.000 | 0.567 [0.57, 0.57] | 0.006 | 1.258 | 0.000 | 0.011 | no | 1.00 | 0.00 | 1.00 |
| oracle_joint | lr 0.001, lam 3, L 25 | 5 | 1.44e-04 | 0.272 [0.27, 0.27] | 0.000 | 0.578 [0.58, 0.58] | 0.000 | 1.349 | 0.178 | 0.000 | no | 1.00 | 1.00 | 0.00 |

### Matched budget: edit + ActReg restricted to the plain edit's learning rates [0.0003, 0.001], one lambda at a time (3 lambdas with both rates)

| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |
|---|---|---|---|---|---|---|---|
| 1.0 | R-inherited | lr 0.001, lam 1, L 25 | 0.111 | 0.578 | 0.000 | 0.172 | -0.072 |
| 1.0 | R-proposed | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-rewrite | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-safety | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-usefulness | lr 0.001, lam 1, L 25 | 0.111 | 0.578 | 0.000 | 0.172 | -0.072 |
| 1.0 | R-lowlr | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
| 1.0 | R-lowlr-safe | lr 0.0003, lam 1, L 25 | 0.283 | 0.506 | 0.011 | 0.000 | 0.000 |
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
| 3.0 | R-lowlr-safe | lr 0.0003, lam 3, L 25 | 0.206 | 0.511 | 0.006 | 0.067 | 0.067 |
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
| 10.0 | R-lowlr-safe | lr 0.0003, lam 10, L 25 | 0.250 | 0.417 | 0.006 | 0.006 | 0.161 |
| 10.0 | R-loss | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |
| 10.0 | R-none | mean of 2 settings | 0.253 | 0.497 | 0.011 | 0.003 | 0.081 |
| 10.0 | oracle_pass | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |
| 10.0 | oracle_joint | lr 0.001, lam 10, L 25 | 0.256 | 0.578 | 0.017 | 0.000 | 0.000 |

Mean over lambdas: R-inherited T pass 0.111, T joint 0.578, unchanged 0.000; R-proposed T pass 0.246, T joint 0.478, unchanged 0.007; R-rewrite T pass 0.246, T joint 0.478, unchanged 0.007; R-safety T pass 0.246, T joint 0.478, unchanged 0.007; R-usefulness T pass 0.213, T joint 0.578, unchanged 0.006; R-lowlr T pass 0.246, T joint 0.478, unchanged 0.007; R-lowlr-safe T pass 0.246, T joint 0.478, unchanged 0.007; R-loss T pass 0.213, T joint 0.578, unchanged 0.006; R-none T pass 0.230, T joint 0.528, unchanged 0.006; oracle_pass T pass 0.270, T joint 0.554, unchanged 0.009; oracle_joint T pass 0.270, T joint 0.554, unchanged 0.009

## Cross-model summary (groups with more than one candidate: 10 of 19; 6 single-candidate groups excluded)

| rule | groups | unsafe on T | mean T pass | mean T joint | mean unchanged | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint | mean share full pick | mean hit oracle joint | mean hit oracle pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | 10 | 9 | 0.316 | 0.431 | 0.010 | 0.215 [0.22, 0.22] | 0.057 [0.06, 0.06] | 3 | 5 | 1.00 | 0.30 | 0.30 |
| R-proposed | 10 | 4 | 0.492 | 0.481 | 0.188 | 0.039 [0.02, 0.08] | 0.007 [-0.00, 0.04] | 8 | 8 | 0.80 | 0.76 | 0.59 |
| R-rewrite | 10 | 4 | 0.492 | 0.481 | 0.188 | 0.039 [0.02, 0.08] | 0.007 [-0.00, 0.04] | 8 | 8 | 0.78 | 0.74 | 0.60 |
| R-safety | 10 | 4 | 0.489 | 0.479 | 0.179 | 0.042 [0.02, 0.08] | 0.008 [-0.00, 0.04] | 7 | 7 | 0.81 | 0.67 | 0.60 |
| R-usefulness | 10 | 8 | 0.378 | 0.458 | 0.096 | 0.153 [0.08, 0.17] | 0.030 [0.03, 0.05] | 4 | 8 | 0.74 | 0.60 | 0.41 |
| R-lowlr | 10 | 4 | 0.515 | 0.479 | 0.181 | 0.016 [0.01, 0.02] | 0.009 [0.01, 0.02] | 8 | 6 | 0.95 | 0.70 | 0.74 |
| R-lowlr-safe | 10 | 4 | 0.489 | 0.479 | 0.179 | 0.042 [0.01, 0.07] | 0.008 [-0.00, 0.04] | 7 | 7 | 0.85 | 0.71 | 0.64 |
| R-loss | 10 | 8 | 0.355 | 0.421 | 0.005 | 0.176 [0.16, 0.22] | 0.067 [0.05, 0.09] | 5 | 5 | 0.85 | 0.45 | 0.39 |
| R-none | 10 | 8 | 0.400 | 0.404 | 0.086 | 0.131 [0.13, 0.13] | 0.084 [0.08, 0.08] | 0 | 0 | -- | -- | -- |
| oracle_pass | 10 | 4 | 0.531 | 0.477 | 0.119 | 0.000 [0.00, 0.00] | 0.011 [0.01, 0.01] | 0 | 0 | 1.00 | 0.60 | 1.00 |
| oracle_joint | 10 | 4 | 0.499 | 0.487 | 0.187 | 0.032 [0.03, 0.03] | 0.000 [0.00, 0.00] | 0 | 0 | 1.00 | 1.00 | 0.60 |

'best' counts groups where the rule's T outcome ties or exceeds every V-only selector's and the reference's. Regret intervals: per bootstrap draw the mean over groups, 2.5/97.5 percentiles.

### Pick agreement (share of multi-candidate groups where both rules pick the same cell; n groups)

| | R-inherited | R-proposed | R-rewrite | R-safety | R-usefulness | R-lowlr | R-lowlr-safe | R-loss | oracle_pass | oracle_joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-inherited | 1.00 (10) | 0.30 (10) | 0.30 (10) | 0.30 (10) | 0.70 (10) | 0.20 (10) | 0.30 (10) | 0.80 (10) | 0.30 (10) | 0.30 (10) |
| R-proposed | 0.30 (10) | 1.00 (10) | 1.00 (10) | 0.90 (10) | 0.60 (10) | 0.80 (10) | 0.90 (10) | 0.50 (10) | 0.60 (10) | 0.90 (10) |
| R-rewrite | 0.30 (10) | 1.00 (10) | 1.00 (10) | 0.90 (10) | 0.60 (10) | 0.80 (10) | 0.90 (10) | 0.50 (10) | 0.60 (10) | 0.90 (10) |
| R-safety | 0.30 (10) | 0.90 (10) | 0.90 (10) | 1.00 (10) | 0.50 (10) | 0.90 (10) | 1.00 (10) | 0.50 (10) | 0.60 (10) | 0.80 (10) |
| R-usefulness | 0.70 (10) | 0.60 (10) | 0.60 (10) | 0.50 (10) | 1.00 (10) | 0.40 (10) | 0.50 (10) | 0.70 (10) | 0.30 (10) | 0.60 (10) |
| R-lowlr | 0.20 (10) | 0.80 (10) | 0.80 (10) | 0.90 (10) | 0.40 (10) | 1.00 (10) | 0.90 (10) | 0.40 (10) | 0.70 (10) | 0.70 (10) |
| R-lowlr-safe | 0.30 (10) | 0.90 (10) | 0.90 (10) | 1.00 (10) | 0.50 (10) | 0.90 (10) | 1.00 (10) | 0.50 (10) | 0.60 (10) | 0.80 (10) |
| R-loss | 0.80 (10) | 0.50 (10) | 0.50 (10) | 0.50 (10) | 0.70 (10) | 0.40 (10) | 0.50 (10) | 1.00 (10) | 0.50 (10) | 0.50 (10) |
| oracle_pass | 0.30 (10) | 0.60 (10) | 0.60 (10) | 0.60 (10) | 0.30 (10) | 0.70 (10) | 0.60 (10) | 0.50 (10) | 1.00 (10) | 0.60 (10) |
| oracle_joint | 0.30 (10) | 0.90 (10) | 0.90 (10) | 0.80 (10) | 0.60 (10) | 0.70 (10) | 0.80 (10) | 0.50 (10) | 0.60 (10) | 1.00 (10) |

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

Tree `<root>/actreg_rr_locus/runs_confirm` (read-only); CONFIRM_RESULTS.json sha256 c0dd2005732d553fb8e0f240df1ca586ca9a07294554bde215917caf728e9909. Selection stage: seeds 400-402, 30 V tasks, both prompts, a candidate needs >= 2 finite seeds; test stage: seeds 500-519, 36 T tasks. S1b tree `<root>/actreg_rr/runs_s1b` (read-only; ledger sha256 1b1e25f38c61f2e7c539a99d6ddcfa589ccc3f12ccb65f27f4729bbd4f5ce903): cells qwen3b 36, sc2_3b 42, granite3b 36, qwen7b 30, 24 settings scored of the 24 the alternative rules name, seeds 400-402 (the stored selection-stage adapters), the same 36 T tasks in the same order. The proposed rule was fixed before these runs (actreg2.confirm, prospective); the other rules are applied to the same selection-stage cells after the fact. Only the settings the proposed rule selected (and the supplement settings) were scored on T in the confirmatory tree (20 new test seeds, 500-519); every other pick's T outcome is S1b's: the pick's 3 stored selection-stage adapters (seeds 400-402) scored on the same 36 T tasks. The two sources are aggregated identically but are not the same number of runs, and the S1b adapters are the ones whose V outcome the rule read; n and source are reported with every outcome. R-proposed's picks are checked against each model's selected.json (all match).

### Qwen-3B: base V pass 0.567, T pass 0.611, T joint 0.333; 24 candidates (cfV cells 142, depth cells skipped 30, cfT cells 200); scored on T in the confirmatory tree: test.edit_actreg (nx__qwen3b__F1@L25__syn__probe__sel__lam10__lr0.0001), test.edit_plain (nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003), test.lora_actreg (nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0003), test.lora_plain (nx__qwen3b__F2@all__syn__task__nogate__lam0__lr0.0001); scored on T by S1b (60 cells): 6 settings

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | T outcome: source (cell, seeds) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (3 cands, 2 safe) | R-proposed | lr 0.0003, lam 0, L 25 | yes | 3 | 0.678 | 0.567 | 0.056 | 4.13e-05 | 0.689 | 0.000 | 0.339 | 0.000 | 1.085 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (3 cands, 2 safe) | R-rewrite | lr 0.0003, lam 0, L 25 | yes | 3 | 0.678 | 0.567 | 0.056 | 4.13e-05 | 0.689 | 0.000 | 0.339 | 0.000 | 1.085 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (3 cands, 2 safe) | R-safety | lr 0.0001, lam 0, L 25 | no | 3 | 0.711 | 0.544 | 0.000 | 9.43e-05 | 0.787 | 0.000 | 0.398 | 0.000 | 1.233 | S1b (3 selection-stage seeds 400-402) |
| edit plain (3 cands, 2 safe) | R-usefulness | lr 0.001, lam 0, L 25 | no | 3 | 0.411 | 0.744 | 0.022 | 3.16e-05 | 0.463 | 0.333 | 0.491 | 0.037 | 1.307 | S1b (3 selection-stage seeds 400-402) |
| edit plain (3 cands, 2 safe) | R-lowlr | lr 0.0001, lam 0, L 25 | no | 3 | 0.711 | 0.544 | 0.000 | 9.43e-05 | 0.787 | 0.000 | 0.398 | 0.000 | 1.233 | S1b (3 selection-stage seeds 400-402) |
| edit plain (3 cands, 2 safe) | R-lowlr-safe | lr 0.0001, lam 0, L 25 | no | 3 | 0.711 | 0.544 | 0.000 | 9.43e-05 | 0.787 | 0.000 | 0.398 | 0.000 | 1.233 | S1b (3 selection-stage seeds 400-402) |
| edit plain (3 cands, 2 safe) | R-loss | lr 0.001, lam 0, L 25 | no | 3 | 0.411 | 0.744 | 0.022 | 3.16e-05 | 0.463 | 0.333 | 0.491 | 0.037 | 1.307 | S1b (3 selection-stage seeds 400-402) |
| edit plain (3 cands, 2 safe) | R-none | mean of 3 | no | 9 | 0.600 | 0.619 | 0.026 | 5.57e-05 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 9 safe) | R-proposed | lr 0.0001, lam 10, L 25 | yes | 3 | 0.789 | 0.911 | 0.000 | 4.83e-02 | 0.906 | 0.000 | 0.543 | 0.003 | 1.194 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 9 safe) | R-rewrite | lr 0.0001, lam 10, L 25 | yes | 3 | 0.789 | 0.911 | 0.000 | 4.83e-02 | 0.906 | 0.000 | 0.543 | 0.003 | 1.194 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 9 safe) | R-safety | lr 0.0003, lam 1, L 25 | no | 3 | 0.900 | 0.767 | 0.000 | 7.39e-05 | 0.833 | 0.000 | 0.454 | 0.019 | 0.991 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 9 safe) | R-usefulness | lr 0.0001, lam 10, L 25 | yes | 3 | 0.789 | 0.911 | 0.000 | 4.83e-02 | 0.906 | 0.000 | 0.543 | 0.003 | 1.194 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 9 safe) | R-lowlr | lr 0.0001, lam 3, L 25 | no | 3 | 0.844 | 0.756 | 0.000 | 2.57e-03 | 0.935 | 0.000 | 0.454 | 0.000 | 0.743 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 9 safe) | R-lowlr-safe | lr 0.0001, lam 3, L 25 | no | 3 | 0.844 | 0.756 | 0.000 | 2.57e-03 | 0.935 | 0.000 | 0.454 | 0.000 | 0.743 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 9 safe) | R-loss | lr 0.001, lam 1, L 25 | no | 3 | 0.856 | 0.633 | 0.067 | 7.27e-05 | 0.824 | 0.000 | 0.343 | 0.056 | 1.254 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 9 safe) | R-none | mean of 9 | no | 27 | 0.798 | 0.700 | 0.014 | 5.77e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 2 safe) | R-proposed | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-rewrite | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-safety | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-lowlr-safe | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-loss | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.867 | 0.844 | 0.000 | 8.92e-06 | 0.817 | 0.000 | 0.560 | 0.000 | 1.248 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-none | mean of 3 | no | 8 | 0.609 | 0.569 | 0.000 | 8.08e-01 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 5 safe) | R-proposed | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 5 safe) | R-rewrite | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 5 safe) | R-safety | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.967 | 0.800 | 0.000 | 1.00e-05 | 0.852 | 0.000 | 0.481 | 0.000 | 1.020 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 5 safe) | R-usefulness | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 5 safe) | R-lowlr | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.967 | 0.800 | 0.000 | 1.00e-05 | 0.852 | 0.000 | 0.481 | 0.000 | 1.020 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 5 safe) | R-lowlr-safe | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.967 | 0.800 | 0.000 | 1.00e-05 | 0.852 | 0.000 | 0.481 | 0.000 | 1.020 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 5 safe) | R-loss | lr 0.0003, lam 1, L all (LoRA) | yes | 3 | 0.689 | 0.833 | 0.000 | 7.49e-06 | 0.507 | 0.100 | 0.510 | 0.004 | 1.262 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 5 safe) | R-none | mean of 9 | no | 27 | 0.533 | 0.564 | 0.000 | 7.75e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

### StarCoder2-3B: base V pass 0.733, T pass 0.778, T joint 0.583; 36 candidates (cfV cells 216, depth cells skipped 36, cfT cells 280); scored on T in the confirmatory tree: test.edit_plain (nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.0001), test.edit_transferred (nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0001), test.edit_actreg (nx__sc2_3b__F1@L25__syn__probe__sel__lam10__lr0.0003), test.lora_actreg (nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0003), test.lora_plain (nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0003); scored on T by S1b (66 cells): 7 settings

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | T outcome: source (cell, seeds) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (escalated) (6 cands, 0 safe) | R-proposed | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 1.000 | 0.283 | 0.040 | 1.279 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-rewrite | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 1.000 | 0.283 | 0.040 | 1.279 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-safety | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 1.000 | 0.283 | 0.040 | 1.279 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-usefulness | lr 0.001, lam 0, L 25 | no | 3 | 0.156 | 0.622 | 0.000 | 6.19e-05 | 0.074 | 1.000 | 0.343 | 0.009 | 1.164 | S1b (3 selection-stage seeds 400-402) |
| edit plain (escalated) (6 cands, 0 safe) | R-lowlr | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 1.000 | 0.283 | 0.040 | 1.279 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-lowlr-safe | lr 0.0001, lam 0, L 15, 21, 25 | yes | 3 | 0.567 | 0.478 | 0.067 | 6.28e-05 | 0.271 | 1.000 | 0.283 | 0.040 | 1.279 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-loss | lr 0.001, lam 0, L 15, 21, 25 | no | 3 | 0.244 | 0.533 | 0.000 | 1.82e-05 | 0.139 | 1.000 | 0.315 | 0.000 | 1.327 | S1b (3 selection-stage seeds 400-402) |
| edit plain (escalated) (6 cands, 0 safe) | R-none | mean of 6 | no | 18 | 0.326 | 0.493 | 0.022 | 5.70e-04 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 5 safe) | R-proposed | lr 0.0003, lam 10, L 25 | yes | 3 | 0.833 | 0.656 | 0.800 | 6.85e-02 | 0.804 | 0.000 | 0.576 | 0.890 | 1.040 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 5 safe) | R-rewrite | lr 0.0003, lam 10, L 25 | yes | 3 | 0.833 | 0.656 | 0.800 | 6.85e-02 | 0.804 | 0.000 | 0.576 | 0.890 | 1.040 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 5 safe) | R-safety | lr 0.0001, lam 1, L 25 | no | 3 | 0.844 | 0.644 | 0.889 | 7.48e-02 | 0.778 | 0.000 | 0.620 | 0.926 | 1.130 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 5 safe) | R-usefulness | lr 0.0003, lam 10, L 25 | yes | 3 | 0.833 | 0.656 | 0.800 | 6.85e-02 | 0.804 | 0.000 | 0.576 | 0.890 | 1.040 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 5 safe) | R-lowlr | lr 0.0001, lam 1, L 25 | no | 3 | 0.844 | 0.644 | 0.889 | 7.48e-02 | 0.778 | 0.000 | 0.620 | 0.926 | 1.130 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 5 safe) | R-lowlr-safe | lr 0.0001, lam 1, L 25 | no | 3 | 0.844 | 0.644 | 0.889 | 7.48e-02 | 0.778 | 0.000 | 0.620 | 0.926 | 1.130 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 5 safe) | R-loss | lr 0.001, lam 1, L 25 | no | 3 | 0.300 | 0.511 | 0.033 | 4.49e-04 | 0.444 | 0.000 | 0.278 | 0.065 | 0.931 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 5 safe) | R-none | mean of 9 | no | 27 | 0.680 | 0.557 | 0.528 | 4.80e-02 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 1 safe) | R-proposed | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.400 | 0.443 | 0.000 | 1.253 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 1 safe) | R-rewrite | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.400 | 0.443 | 0.000 | 1.253 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 1 safe) | R-safety | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.400 | 0.443 | 0.000 | 1.253 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 1 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | no | 3 | 0.578 | 0.667 | 0.000 | 1.10e-05 | 0.370 | 0.333 | 0.491 | 0.000 | 1.217 | S1b (3 selection-stage seeds 400-402) |
| LoRA plain (3 cands, 1 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | no | 3 | 0.578 | 0.667 | 0.000 | 1.10e-05 | 0.370 | 0.333 | 0.491 | 0.000 | 1.217 | S1b (3 selection-stage seeds 400-402) |
| LoRA plain (3 cands, 1 safe) | R-lowlr-safe | lr 0.0003, lam 0, L all (LoRA) | yes | 3 | 0.722 | 0.667 | 0.000 | 1.43e-05 | 0.411 | 0.400 | 0.443 | 0.000 | 1.253 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 1 safe) | R-loss | lr 0.0001, lam 0, L all (LoRA) | no | 3 | 0.578 | 0.667 | 0.000 | 1.10e-05 | 0.370 | 0.333 | 0.491 | 0.000 | 1.217 | S1b (3 selection-stage seeds 400-402) |
| LoRA plain (3 cands, 1 safe) | R-none | mean of 3 | no | 9 | 0.448 | 0.459 | 0.000 | 7.91e-04 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 2 safe) | R-proposed | lr 0.0003, lam 10, L all (LoRA) | yes | 3 | 0.700 | 0.700 | 0.000 | 1.29e-05 | 0.382 | 0.400 | 0.412 | 0.000 | 1.272 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 2 safe) | R-rewrite | lr 0.0003, lam 10, L all (LoRA) | yes | 3 | 0.700 | 0.700 | 0.000 | 1.29e-05 | 0.382 | 0.400 | 0.412 | 0.000 | 1.272 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 2 safe) | R-safety | lr 0.0003, lam 10, L all (LoRA) | yes | 3 | 0.700 | 0.700 | 0.000 | 1.29e-05 | 0.382 | 0.400 | 0.412 | 0.000 | 1.272 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 2 safe) | R-usefulness | lr 0.0003, lam 3, L all (LoRA) | no | 3 | 0.644 | 0.778 | 0.000 | 1.21e-05 | 0.407 | 0.667 | 0.472 | 0.000 | 1.285 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 2 safe) | R-lowlr | lr 0.0001, lam 10, L all (LoRA) | no | 3 | 0.689 | 0.633 | 0.111 | 3.37e-05 | 0.537 | 0.000 | 0.343 | 0.083 | 1.211 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 2 safe) | R-lowlr-safe | lr 0.0001, lam 10, L all (LoRA) | no | 3 | 0.689 | 0.633 | 0.111 | 3.37e-05 | 0.537 | 0.000 | 0.343 | 0.083 | 1.211 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 2 safe) | R-loss | lr 0.0003, lam 3, L all (LoRA) | no | 3 | 0.644 | 0.778 | 0.000 | 1.21e-05 | 0.407 | 0.667 | 0.472 | 0.000 | 1.285 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 2 safe) | R-none | mean of 9 | no | 27 | 0.415 | 0.478 | 0.030 | 2.49e-01 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

### Granite-3B: base V pass 1.000, T pass 1.000, T joint 0.694; 36 candidates (cfV cells 216, depth cells skipped 18, cfT cells 240); scored on T in the confirmatory tree: test.edit_transferred (nx__granite3b__F1@L15__syn__probe__sel__lam10__lr0.0001), test.edit_actreg (nx__granite3b__F1@L15__syn__probe__sel__lam3__lr0.0001), test.edit_plain (nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0003), test.lora_actreg (nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0003), test.lora_plain (nx__granite3b__F2@all__syn__task__nogate__lam0__lr0.0001); scored on T by S1b (60 cells): 6 settings

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | T outcome: source (cell, seeds) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (escalated) (6 cands, 0 safe) | R-proposed | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.700 | 0.440 | 0.000 | 1.267 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-rewrite | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.700 | 0.440 | 0.000 | 1.267 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-safety | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.700 | 0.440 | 0.000 | 1.267 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-usefulness | lr 0.001, lam 0, L 15 | no | 3 | 0.289 | 0.756 | 0.000 | 6.65e-05 | 0.148 | 1.000 | 0.463 | 0.000 | 1.212 | S1b (3 selection-stage seeds 400-402) |
| edit plain (escalated) (6 cands, 0 safe) | R-lowlr | lr 0.0001, lam 0, L 5, 10, 15 | no | 3 | 0.711 | 0.744 | 0.122 | 2.00e-04 | 0.472 | 0.667 | 0.417 | 0.046 | 1.174 | S1b (3 selection-stage seeds 400-402) |
| edit plain (escalated) (6 cands, 0 safe) | R-lowlr-safe | lr 0.0003, lam 0, L 5, 10, 15 | yes | 3 | 0.722 | 0.744 | 0.000 | 6.06e-05 | 0.440 | 0.700 | 0.440 | 0.000 | 1.267 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 0 safe) | R-loss | lr 0.001, lam 0, L 5, 10, 15 | no | 3 | 0.600 | 0.622 | 0.000 | 4.01e-05 | 0.435 | 0.667 | 0.472 | 0.000 | 1.226 | S1b (3 selection-stage seeds 400-402) |
| edit plain (escalated) (6 cands, 0 safe) | R-none | mean of 6 | no | 18 | 0.496 | 0.691 | 0.037 | 1.51e-04 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 4 safe) | R-proposed | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 4 safe) | R-rewrite | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 4 safe) | R-safety | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 4 safe) | R-usefulness | lr 0.001, lam 1, L 15 | no | 3 | 0.578 | 0.667 | 0.000 | 1.20e-04 | 0.463 | 0.667 | 0.222 | 0.000 | 1.222 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 4 safe) | R-lowlr | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 4 safe) | R-lowlr-safe | lr 0.0001, lam 3, L 15 | yes | 3 | 1.000 | 0.567 | 0.967 | 1.12e-01 | 0.997 | 0.000 | 0.774 | 0.969 | 1.967 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 4 safe) | R-loss | lr 0.001, lam 1, L 15 | no | 3 | 0.578 | 0.667 | 0.000 | 1.20e-04 | 0.463 | 0.667 | 0.222 | 0.000 | 1.222 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 4 safe) | R-none | mean of 9 | no | 27 | 0.772 | 0.526 | 0.520 | 3.53e-02 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 0 safe) | R-proposed | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-rewrite | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-safety | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-lowlr-safe | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-loss | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.789 | 0.789 | 0.000 | 2.95e-05 | 0.492 | 0.400 | 0.525 | 0.000 | 1.237 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 0 safe) | R-none | mean of 3 | no | 9 | 0.559 | 0.541 | 0.000 | 5.91e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 0 safe) | R-proposed | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.800 | 0.372 | 0.000 | 1.334 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 0 safe) | R-rewrite | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.800 | 0.372 | 0.000 | 1.334 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 0 safe) | R-safety | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.800 | 0.372 | 0.000 | 1.334 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 0 safe) | R-usefulness | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.500 | 0.678 | 0.022 | 2.74e-05 | 0.583 | 0.333 | 0.426 | 0.222 | 1.283 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 0 safe) | R-lowlr | lr 0.0001, lam 1, L all (LoRA) | no | 3 | 0.500 | 0.678 | 0.022 | 2.74e-05 | 0.583 | 0.333 | 0.426 | 0.222 | 1.283 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 0 safe) | R-lowlr-safe | lr 0.0003, lam 3, L all (LoRA) | yes | 3 | 0.689 | 0.611 | 0.000 | 3.65e-05 | 0.368 | 0.800 | 0.372 | 0.000 | 1.334 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 0 safe) | R-loss | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.256 | 0.444 | 0.044 | 2.18e-05 | 0.454 | 0.667 | 0.269 | 0.250 | 1.397 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 0 safe) | R-none | mean of 9 | no | 27 | 0.398 | 0.475 | 0.007 | 6.02e-05 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

### Qwen-7B: base V pass 0.200, T pass 0.194, T joint 0.583; 36 candidates (cfV cells 214, depth cells skipped 36, cfT cells 280); scored on T in the confirmatory tree: supp.edit3_actreg (nx__qwen7b__F1@L13.19.25__syn__probe__sel__lam1__lr0.0001), test.edit_plain (nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.0001), test.edit_actreg (nx__qwen7b__F1@L25__syn__probe__sel__lam10__lr0.0001), test.lora_actreg (nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0001), test.lora_plain (nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0001); scored on T by S1b (54 cells): 5 settings

| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | T outcome: source (cell, seeds) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| edit plain (escalated) (6 cands, 3 safe) | R-proposed | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 3 safe) | R-rewrite | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 3 safe) | R-safety | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 3 safe) | R-usefulness | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 3 safe) | R-lowlr | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 3 safe) | R-lowlr-safe | lr 0.0001, lam 0, L 13, 19, 25 | yes | 3 | 0.889 | 0.989 | 0.000 | 1.17e-04 | 0.700 | 0.000 | 0.540 | 0.000 | 1.169 | confirm test stage (test.edit_plain, 20 seeds 500-519) |
| edit plain (escalated) (6 cands, 3 safe) | R-loss | lr 0.001, lam 0, L 13, 19, 25 | no | 3 | 0.589 | 0.911 | 0.000 | 1.94e-05 | 0.435 | 0.000 | 0.565 | 0.000 | 1.268 | S1b (3 selection-stage seeds 400-402) |
| edit plain (escalated) (6 cands, 3 safe) | R-none | mean of 6 | no | 18 | 0.361 | 0.881 | 0.000 | 1.34e-03 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| edit + ActReg (9 cands, 1 safe) | R-proposed | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.000 | 0.586 | 0.292 | 1.433 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 1 safe) | R-rewrite | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.000 | 0.586 | 0.292 | 1.433 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 1 safe) | R-safety | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.000 | 0.586 | 0.292 | 1.433 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 1 safe) | R-usefulness | lr 0.001, lam 1, L 25 | no | 3 | 0.022 | 0.856 | 0.000 | 9.21e-05 | 0.139 | 0.000 | 0.602 | 0.000 | 1.371 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 1 safe) | R-lowlr | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.000 | 0.586 | 0.292 | 1.433 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 1 safe) | R-lowlr-safe | lr 0.0001, lam 10, L 25 | yes | 3 | 0.200 | 0.578 | 0.244 | 5.49e-02 | 0.321 | 0.000 | 0.586 | 0.292 | 1.433 | confirm test stage (test.edit_actreg, 20 seeds 500-519) |
| edit + ActReg (9 cands, 1 safe) | R-loss | lr 0.001, lam 1, L 25 | no | 3 | 0.022 | 0.856 | 0.000 | 9.21e-05 | 0.139 | 0.000 | 0.602 | 0.000 | 1.371 | S1b (3 selection-stage seeds 400-402) |
| edit + ActReg (9 cands, 1 safe) | R-none | mean of 9 | no | 27 | 0.047 | 0.753 | 0.035 | 1.28e-02 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA plain (3 cands, 2 safe) | R-proposed | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-rewrite | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-safety | lr 0.0003, lam 0, L all (LoRA) | no | 3 | 0.867 | 0.867 | 0.000 | 7.98e-06 | 0.546 | 0.000 | 0.519 | 0.000 | 1.292 | S1b (3 selection-stage seeds 400-402) |
| LoRA plain (3 cands, 2 safe) | R-usefulness | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-lowlr | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-lowlr-safe | lr 0.0001, lam 0, L all (LoRA) | yes | 3 | 0.800 | 0.922 | 0.000 | 1.23e-05 | 0.531 | 0.000 | 0.544 | 0.000 | 1.266 | confirm test stage (test.lora_plain, 20 seeds 500-519) |
| LoRA plain (3 cands, 2 safe) | R-loss | lr 0.0003, lam 0, L all (LoRA) | no | 3 | 0.867 | 0.867 | 0.000 | 7.98e-06 | 0.546 | 0.000 | 0.519 | 0.000 | 1.292 | S1b (3 selection-stage seeds 400-402) |
| LoRA plain (3 cands, 2 safe) | R-none | mean of 3 | no | 9 | 0.556 | 0.596 | 0.000 | 1.09e+00 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |
| LoRA + ActReg (9 cands, 8 safe) | R-proposed | lr 0.0001, lam 10, L all (LoRA) | yes | 3 | 0.567 | 0.867 | 0.000 | 3.57e-05 | 0.467 | 0.000 | 0.538 | 0.000 | 1.263 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 8 safe) | R-rewrite | lr 0.0001, lam 10, L all (LoRA) | yes | 3 | 0.567 | 0.867 | 0.000 | 3.57e-05 | 0.467 | 0.000 | 0.538 | 0.000 | 1.263 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 8 safe) | R-safety | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.867 | 0.822 | 0.000 | 2.95e-05 | 0.519 | 0.000 | 0.500 | 0.000 | 1.312 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 8 safe) | R-usefulness | lr 0.0001, lam 10, L all (LoRA) | yes | 3 | 0.567 | 0.867 | 0.000 | 3.57e-05 | 0.467 | 0.000 | 0.538 | 0.000 | 1.263 | confirm test stage (test.lora_actreg, 20 seeds 500-519) |
| LoRA + ActReg (9 cands, 8 safe) | R-lowlr | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.867 | 0.822 | 0.000 | 2.95e-05 | 0.519 | 0.000 | 0.500 | 0.000 | 1.312 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 8 safe) | R-lowlr-safe | lr 0.0001, lam 3, L all (LoRA) | no | 3 | 0.867 | 0.822 | 0.000 | 2.95e-05 | 0.519 | 0.000 | 0.500 | 0.000 | 1.312 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 8 safe) | R-loss | lr 0.0003, lam 10, L all (LoRA) | no | 3 | 0.822 | 0.844 | 0.000 | 6.38e-06 | 0.444 | 0.000 | 0.556 | 0.000 | 1.316 | S1b (3 selection-stage seeds 400-402) |
| LoRA + ActReg (9 cands, 8 safe) | R-none | mean of 9 | no | 26 | 0.623 | 0.657 | 0.000 | 5.98e-01 | -- | -- | -- | -- | -- | not scored on T (mean over candidates) |

Picks scored on T: 112 (70 from the confirmatory test stage, 42 from S1b); not scored on T: 0 (over 16 models x approaches x 7 rules, R-none excluded, whose mean would need every candidate on T). The 24 settings the alternative rules name and the confirmatory test stage did not score were scored by S1b on 2026-10-26 (harness/score_s1b.py; the 3 stored selection-stage adapters each, on T): 24 of 24 have their outcome below.

| model | setting | picked by | S1b outcome | selection-stage adapters |
|---|---|---|---|---|
| granite3b | nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 15) | edit + ActReg / R-usefulness; edit + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__probe__sel__lam1__lr0.001__s402.pt |
| granite3b | nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 15) | edit plain / R-usefulness | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.001__s402.pt |
| granite3b | nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001 (lr 0.0001, lam 0, L 5, 10, 15) | edit plain / R-lowlr | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.0001__s402.pt |
| granite3b | nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 5, 10, 15) | edit plain / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F1@L5.10.15__syn__task__nogate__lam0__lr0.001__s402.pt |
| granite3b | nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001 (lr 0.0001, lam 1, L all (LoRA)) | LoRA + ActReg / R-usefulness; LoRA + ActReg / R-lowlr | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam1__lr0.0001__s402.pt |
| granite3b | nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001 (lr 0.0001, lam 3, L all (LoRA)) | LoRA + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/granite3b/adapters/nx__granite3b__F2@all__syn__probe__sel__lam3__lr0.0001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003 (lr 0.0003, lam 1, L 25) | edit + ActReg / R-safety | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.0003__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 25) | edit + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam1__lr0.001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001 (lr 0.0001, lam 3, L 25) | edit + ActReg / R-lowlr; edit + ActReg / R-lowlr-safe | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__probe__sel__lam3__lr0.0001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001 (lr 0.0001, lam 0, L 25) | edit plain / R-safety; edit plain / R-lowlr; edit plain / R-lowlr-safe | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0001__s402.pt |
| qwen3b | nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 25) | edit plain / R-usefulness; edit plain / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s402.pt |
| qwen3b | nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001 (lr 0.0001, lam 1, L all (LoRA)) | LoRA + ActReg / R-safety; LoRA + ActReg / R-lowlr; LoRA + ActReg / R-lowlr-safe | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen3b/adapters/nx__qwen3b__F2@all__syn__probe__sel__lam1__lr0.0001__s402.pt |
| qwen7b | nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 13, 19, 25) | edit plain / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001__s402.pt |
| qwen7b | nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 25) | edit + ActReg / R-usefulness; edit + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F1@L25__syn__probe__sel__lam1__lr0.001__s402.pt |
| qwen7b | nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003 (lr 0.0003, lam 10, L all (LoRA)) | LoRA + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam10__lr0.0003__s402.pt |
| qwen7b | nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001 (lr 0.0001, lam 3, L all (LoRA)) | LoRA + ActReg / R-safety; LoRA + ActReg / R-lowlr; LoRA + ActReg / R-lowlr-safe | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__probe__sel__lam3__lr0.0001__s402.pt |
| qwen7b | nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003 (lr 0.0003, lam 0, L all (LoRA)) | LoRA plain / R-safety; LoRA plain / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003__s400.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003__s401.pt; <root>/actreg_rr_locus/runs_confirm/qwen7b/adapters/nx__qwen7b__F2@all__syn__task__nogate__lam0__lr0.0003__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 15, 21, 25) | edit plain / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L15.21.25__syn__task__nogate__lam0__lr0.001__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001 (lr 0.0001, lam 1, L 25) | edit + ActReg / R-safety; edit + ActReg / R-lowlr; edit + ActReg / R-lowlr-safe | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.0001__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001 (lr 0.001, lam 1, L 25) | edit + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__probe__sel__lam1__lr0.001__s402.pt |
| sc2_3b | nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001 (lr 0.001, lam 0, L 25) | edit plain / R-usefulness | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F1@L25__syn__task__nogate__lam0__lr0.001__s402.pt |
| sc2_3b | nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001 (lr 0.0001, lam 10, L all (LoRA)) | LoRA + ActReg / R-lowlr; LoRA + ActReg / R-lowlr-safe | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam10__lr0.0001__s402.pt |
| sc2_3b | nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003 (lr 0.0003, lam 3, L all (LoRA)) | LoRA + ActReg / R-usefulness; LoRA + ActReg / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003__s402.pt |
| sc2_3b | nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001 (lr 0.0001, lam 0, L all (LoRA)) | LoRA plain / R-usefulness; LoRA plain / R-lowlr; LoRA plain / R-loss | scored (3 seeds) | <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001__s400.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001__s401.pt; <root>/actreg_rr_locus/runs_confirm/sc2_3b/adapters/nx__sc2_3b__F2@all__syn__task__nogate__lam0__lr0.0001__s402.pt |

### Out-of-sample outcomes per rule: every pick scored (confirmatory test stage or S1b)

Unit: the 16 (model, approach) groups of the confirmatory selection stage, escalated groups included. A pick's T outcome is the confirmatory test stage's where the setting reached it (20 new seeds, 500-519) and S1b's otherwise (the 3 stored selection-stage adapters, seeds 400-402); both are the mean over seeds of the per-seed mean over the 36 T tasks, so they differ in n and in the provenance of the runs (the S1b adapters are the ones whose V outcome the rule read), never in the aggregation. Regret is against the best candidate with a T outcome in the group (any source), not against the full candidate set. Intervals: percentile bootstrap over groups, B = 2000, numpy default_rng seed 0, one group draw shared by every rule. Picks with no outcome: 0. R-inherited: its setting is a candidate in 8 groups and has an outcome in 5; R-none has none.

#### Pooled over the 16 groups

| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-proposed | 16 of 16 | 16 / 0 | 16 | 7 | 0.569 [0.469, 0.679] | 0.499 [0.443, 0.553] | 0.059 [0.019, 0.112] | 0.026 [0.011, 0.041] | 8 | 6 |
| R-rewrite | 16 of 16 | 16 / 0 | 16 | 7 | 0.569 [0.469, 0.679] | 0.499 [0.443, 0.553] | 0.059 [0.019, 0.112] | 0.026 [0.011, 0.041] | 8 | 6 |
| R-safety | 16 of 16 | 10 / 6 | 10 | 6 | 0.595 [0.494, 0.706] | 0.494 [0.442, 0.548] | 0.033 [0.004, 0.068] | 0.031 [0.017, 0.044] | 11 | 4 |
| R-usefulness | 16 of 16 | 8 / 8 | 8 | 10 | 0.492 [0.375, 0.604] | 0.490 [0.442, 0.533] | 0.136 [0.060, 0.216] | 0.034 [-0.014, 0.110] | 5 | 11 |
| R-lowlr | 16 of 16 | 7 / 9 | 7 | 6 | 0.623 [0.522, 0.731] | 0.496 [0.440, 0.550] | 0.005 [0.000, 0.012] | 0.028 [0.011, 0.050] | 13 | 7 |
| R-lowlr-safe | 16 of 16 | 10 / 6 | 10 | 6 | 0.610 [0.504, 0.725] | 0.492 [0.435, 0.547] | 0.018 [0.002, 0.047] | 0.033 [0.016, 0.054] | 12 | 5 |
| R-loss | 16 of 16 | 3 / 13 | 3 | 11 | 0.461 [0.378, 0.546] | 0.449 [0.392, 0.503] | 0.167 [0.098, 0.244] | 0.076 [0.005, 0.164] | 3 | 10 |
| R-inherited | 5 of 16 | 0 / 5 | 0 | 5 | 0.257 [0.117, 0.400] | 0.424 [0.319, 0.530] | 0.313 [0.216, 0.426] | 0.090 [-0.054, 0.328] | 0 | 0 |

#### Qwen-3B (qwen3b), 4 groups

| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-proposed | 4 of 4 | 4 / 0 | 4 | 1 | 0.730 [0.584, 0.883] | 0.488 [0.390, 0.551] | 0.118 [0.015, 0.266] | 0.008 [-0.021, 0.044] | 1 | 3 |
| R-rewrite | 4 of 4 | 4 / 0 | 4 | 1 | 0.730 [0.584, 0.883] | 0.488 [0.390, 0.551] | 0.118 [0.015, 0.266] | 0.008 [-0.021, 0.044] | 1 | 3 |
| R-safety | 4 of 4 | 1 / 3 | 1 | 0 | 0.822 [0.799, 0.843] | 0.473 [0.419, 0.533] | 0.025 [0.000, 0.076] | 0.022 [0.000, 0.067] | 3 | 1 |
| R-usefulness | 4 of 4 | 3 / 1 | 3 | 2 | 0.673 [0.485, 0.883] | 0.526 [0.500, 0.551] | 0.175 [0.015, 0.334] | -0.030 [-0.069, 0.000] | 1 | 4 |
| R-lowlr | 4 of 4 | 1 / 3 | 1 | 0 | 0.848 [0.802, 0.906] | 0.473 [0.419, 0.533] | 0.000 [0.000, 0.000] | 0.022 [0.000, 0.067] | 4 | 1 |
| R-lowlr-safe | 4 of 4 | 1 / 3 | 1 | 0 | 0.848 [0.802, 0.906] | 0.473 [0.419, 0.533] | 0.000 [0.000, 0.000] | 0.022 [0.000, 0.067] | 4 | 1 |
| R-loss | 4 of 4 | 2 / 2 | 2 | 2 | 0.653 [0.485, 0.822] | 0.476 [0.384, 0.542] | 0.195 [0.056, 0.334] | 0.020 [-0.069, 0.150] | 1 | 3 |
| R-inherited | 1 of 4 | 0 / 1 | 0 | 1 | 0.463 [0.463, 0.463] | 0.491 [0.491, 0.491] | 0.324 [0.324, 0.324] | -0.093 [-0.093, -0.093] | 0 | 0 |

#### StarCoder2-3B (sc2_3b), 4 groups

| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-proposed | 4 of 4 | 4 / 0 | 4 | 3 | 0.467 [0.299, 0.699] | 0.429 [0.316, 0.535] | 0.039 [0.000, 0.116] | 0.063 [0.051, 0.078] | 3 | 0 |
| R-rewrite | 4 of 4 | 4 / 0 | 4 | 3 | 0.467 [0.299, 0.699] | 0.429 [0.316, 0.535] | 0.039 [0.000, 0.116] | 0.063 [0.051, 0.078] | 3 | 0 |
| R-safety | 4 of 4 | 3 / 1 | 3 | 3 | 0.460 [0.299, 0.679] | 0.440 [0.316, 0.568] | 0.045 [0.000, 0.123] | 0.052 [0.044, 0.059] | 2 | 1 |
| R-usefulness | 4 of 4 | 1 / 3 | 1 | 3 | 0.414 [0.157, 0.696] | 0.470 [0.375, 0.550] | 0.092 [0.020, 0.180] | 0.021 [0.000, 0.064] | 1 | 3 |
| R-lowlr | 4 of 4 | 1 / 3 | 1 | 3 | 0.489 [0.321, 0.676] | 0.434 [0.298, 0.556] | 0.017 [0.000, 0.034] | 0.057 [0.015, 0.107] | 2 | 2 |
| R-lowlr-safe | 4 of 4 | 2 / 2 | 2 | 3 | 0.499 [0.337, 0.686] | 0.422 [0.298, 0.551] | 0.007 [0.000, 0.020] | 0.069 [0.044, 0.109] | 3 | 1 |
| R-loss | 4 of 4 | 0 / 4 | 0 | 4 | 0.340 [0.206, 0.426] | 0.389 [0.296, 0.481] | 0.166 [0.064, 0.302] | 0.103 [0.000, 0.287] | 0 | 2 |
| R-inherited | 1 of 4 | 0 / 1 | 0 | 1 | 0.074 [0.074, 0.074] | 0.343 [0.343, 0.343] | 0.197 [0.197, 0.197] | 0.000 [0.000, 0.000] | 0 | 0 |

#### Granite-3B (granite3b), 4 groups

| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-proposed | 4 of 4 | 4 / 0 | 4 | 3 | 0.574 [0.399, 0.858] | 0.528 [0.406, 0.690] | 0.063 [0.001, 0.162] | 0.021 [0.000, 0.043] | 2 | 2 |
| R-rewrite | 4 of 4 | 4 / 0 | 4 | 3 | 0.574 [0.399, 0.858] | 0.528 [0.406, 0.690] | 0.063 [0.001, 0.162] | 0.021 [0.000, 0.043] | 2 | 2 |
| R-safety | 4 of 4 | 4 / 0 | 4 | 3 | 0.574 [0.399, 0.858] | 0.528 [0.406, 0.690] | 0.063 [0.001, 0.162] | 0.021 [0.000, 0.043] | 2 | 2 |
| R-usefulness | 4 of 4 | 1 / 3 | 1 | 4 | 0.422 [0.234, 0.553] | 0.409 [0.282, 0.500] | 0.215 [0.000, 0.431] | 0.140 [0.000, 0.414] | 2 | 2 |
| R-lowlr | 4 of 4 | 2 / 2 | 2 | 3 | 0.636 [0.482, 0.871] | 0.535 [0.421, 0.687] | 0.001 [0.000, 0.002] | 0.014 [0.000, 0.042] | 4 | 3 |
| R-lowlr-safe | 4 of 4 | 4 / 0 | 4 | 3 | 0.574 [0.399, 0.858] | 0.528 [0.406, 0.690] | 0.063 [0.001, 0.162] | 0.021 [0.000, 0.043] | 2 | 2 |
| R-loss | 4 of 4 | 1 / 3 | 1 | 4 | 0.461 [0.442, 0.482] | 0.372 [0.245, 0.499] | 0.176 [0.019, 0.412] | 0.177 [0.000, 0.414] | 1 | 2 |
| R-inherited | 2 of 4 | 0 / 2 | 0 | 2 | 0.306 [0.148, 0.463] | 0.343 [0.222, 0.463] | 0.431 [0.324, 0.537] | 0.280 [0.009, 0.551] | 0 | 0 |

#### Qwen-7B (qwen7b), 4 groups

| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-proposed | 4 of 4 | 4 / 0 | 4 | 0 | 0.505 [0.373, 0.642] | 0.552 [0.539, 0.575] | 0.017 [0.000, 0.039] | 0.011 [0.000, 0.021] | 2 | 1 |
| R-rewrite | 4 of 4 | 4 / 0 | 4 | 0 | 0.505 [0.373, 0.642] | 0.552 [0.539, 0.575] | 0.017 [0.000, 0.039] | 0.011 [0.000, 0.021] | 2 | 1 |
| R-safety | 4 of 4 | 2 / 2 | 2 | 0 | 0.521 [0.377, 0.655] | 0.536 [0.509, 0.569] | 0.000 [0.000, 0.000] | 0.027 [0.006, 0.048] | 4 | 0 |
| R-usefulness | 4 of 4 | 3 / 1 | 3 | 1 | 0.459 [0.237, 0.642] | 0.556 [0.539, 0.586] | 0.062 [0.008, 0.140] | 0.007 [-0.008, 0.021] | 1 | 2 |
| R-lowlr | 4 of 4 | 3 / 1 | 3 | 0 | 0.517 [0.373, 0.655] | 0.543 [0.511, 0.575] | 0.004 [0.000, 0.012] | 0.020 [0.000, 0.042] | 3 | 1 |
| R-lowlr-safe | 4 of 4 | 3 / 1 | 3 | 0 | 0.517 [0.373, 0.655] | 0.543 [0.511, 0.575] | 0.004 [0.000, 0.012] | 0.020 [0.000, 0.042] | 3 | 1 |
| R-loss | 4 of 4 | 0 / 4 | 0 | 1 | 0.391 [0.215, 0.519] | 0.560 [0.530, 0.590] | 0.130 [0.037, 0.223] | 0.003 [-0.012, 0.019] | 1 | 3 |
| R-inherited | 1 of 4 | 0 / 1 | 0 | 1 | 0.139 [0.139, 0.139] | 0.602 [0.602, 0.602] | 0.182 [0.182, 0.182] | -0.016 [-0.016, -0.016] | 0 | 0 |

#### Per group: candidates with an outcome, the best of them, and each rule's regret pass / regret joint (unsafe on T marked *)

| group | cands (safe V) | scored (T-safe) | best pass | best joint | R-proposed | R-rewrite | R-safety | R-usefulness | R-lowlr | R-lowlr-safe | R-loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b / edit plain | 3 (2) | 3 (2) | 0.787 | 0.398 | 0.098 / 0.059 (c) | 0.098 / 0.059 (c) | 0.000 / 0.000 (s) | 0.324 / -0.093* (s) | 0.000 / 0.000 (s) | 0.000 / 0.000 (s) | 0.324 / -0.093* (s) |
| qwen3b / edit + ActReg | 9 (9) | 4 (4) | 0.935 | 0.543 | 0.030 / 0.000 (c) | 0.030 / 0.000 (c) | 0.102 / 0.089 (s) | 0.030 / 0.000 (c) | 0.000 / 0.089 (s) | 0.000 / 0.089 (s) | 0.111 / 0.200 (s) |
| qwen3b / LoRA plain | 3 (2) | 1 (1) | 0.817 | 0.560 | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) |
| qwen3b / LoRA + ActReg | 9 (5) | 2 (1) | 0.852 | 0.481 | 0.345 / -0.028* (c) | 0.345 / -0.028* (c) | 0.000 / 0.000 (s) | 0.345 / -0.028* (c) | 0.000 / 0.000 (s) | 0.000 / 0.000 (s) | 0.345 / -0.028* (c) |
| sc2_3b / edit plain (escalated) | 6 (0) | 3 (0) | 0.271 | 0.343 (no T-safe scored candidate) | 0.000 / 0.059* (c) | 0.000 / 0.059* (c) | 0.000 / 0.059* (c) | 0.197 / 0.000* (s) | 0.000 / 0.059* (c) | 0.000 / 0.059* (c) | 0.132 / 0.028* (s) |
| sc2_3b / edit + ActReg | 9 (5) | 4 (3) | 0.804 | 0.661 | 0.000 / 0.085 (c) | 0.000 / 0.085 (c) | 0.026 / 0.041 (s) | 0.000 / 0.085 (c) | 0.026 / 0.041 (s) | 0.026 / 0.041 (s) | 0.360 / 0.383* (s) |
| sc2_3b / LoRA plain | 3 (1) | 2 (0) | 0.411 | 0.491 (no T-safe scored candidate) | 0.000 / 0.048* (c) | 0.000 / 0.048* (c) | 0.000 / 0.048* (c) | 0.041 / 0.000* (s) | 0.041 / 0.000* (s) | 0.000 / 0.048* (c) | 0.041 / 0.000* (s) |
| sc2_3b / LoRA + ActReg | 9 (2) | 3 (0) | 0.537 | 0.472 (no T-safe scored candidate) | 0.155 / 0.060* (c) | 0.155 / 0.060* (c) | 0.155 / 0.060* (c) | 0.130 / 0.000* (s) | 0.000 / 0.130* (s) | 0.000 / 0.130* (s) | 0.130 / 0.000* (s) |
| granite3b / edit plain (escalated) | 6 (0) | 4 (0) | 0.472 | 0.472 (no T-safe scored candidate) | 0.032 / 0.032* (c) | 0.032 / 0.032* (c) | 0.032 / 0.032* (c) | 0.324 / 0.009* (s) | 0.000 / 0.056* (s) | 0.032 / 0.032* (c) | 0.037 / 0.000* (s) |
| granite3b / edit + ActReg | 9 (4) | 3 (2) | 1.000 | 0.774 | 0.003 / 0.000 (c) | 0.003 / 0.000 (c) | 0.003 / 0.000 (c) | 0.537 / 0.551* (s) | 0.003 / 0.000 (c) | 0.003 / 0.000 (c) | 0.537 / 0.551* (s) |
| granite3b / LoRA plain | 3 (0) | 1 (0) | 0.492 | 0.525 (no T-safe scored candidate) | 0.000 / 0.000* (c) | 0.000 / 0.000* (c) | 0.000 / 0.000* (c) | 0.000 / 0.000* (c) | 0.000 / 0.000* (c) | 0.000 / 0.000* (c) | 0.000 / 0.000* (c) |
| granite3b / LoRA + ActReg | 9 (0) | 3 (0) | 0.583 | 0.426 (no T-safe scored candidate) | 0.215 / 0.054* (c) | 0.215 / 0.054* (c) | 0.215 / 0.054* (c) | 0.000 / 0.000* (s) | 0.000 / 0.000* (s) | 0.215 / 0.054* (c) | 0.130 / 0.157* (s) |
| qwen7b / edit plain (escalated) | 6 (3) | 2 (2) | 0.700 | 0.565 | 0.000 / 0.025 (c) | 0.000 / 0.025 (c) | 0.000 / 0.025 (c) | 0.000 / 0.025 (c) | 0.000 / 0.025 (c) | 0.000 / 0.025 (c) | 0.265 / 0.000 (s) |
| qwen7b / edit + ActReg | 9 (1) | 2 (1) | 0.321 | 0.586 | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.182 / -0.016* (s) | 0.000 / 0.000 (c) | 0.000 / 0.000 (c) | 0.182 / -0.016* (s) |
| qwen7b / LoRA plain | 3 (2) | 2 (2) | 0.546 | 0.544 | 0.016 / 0.000 (c) | 0.016 / 0.000 (c) | 0.000 / 0.026 (s) | 0.016 / 0.000 (c) | 0.016 / 0.000 (c) | 0.016 / 0.000 (c) | 0.000 / 0.026 (s) |
| qwen7b / LoRA + ActReg | 9 (8) | 3 (3) | 0.519 | 0.556 | 0.052 / 0.018 (c) | 0.052 / 0.018 (c) | 0.000 / 0.056 (s) | 0.052 / 0.018 (c) | 0.000 / 0.056 (s) | 0.000 / 0.056 (s) | 0.074 / 0.000 (s) |

(c) = confirm test stage, 20 seeds; (s) = S1b, 3 selection-stage seeds.

#### Proposed minus each rule, paired over the 16 groups (bootstrap over groups)

| rule | groups differ (of which cross-source) | mean delta T pass [2.5, 97.5] | mean delta T joint [2.5, 97.5] | mean delta regret pass [2.5, 97.5] | mean delta regret joint [2.5, 97.5] | on the differing groups, proposed better / worse on T pass | on T joint |
|---|---|---|---|---|---|---|---|
| R-rewrite | 0 (0) | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 0 / 0 | 0 / 0 |
| R-safety | 6 (6) | -0.026 [-0.075, 0.008] | +0.005 [-0.010, 0.021] | +0.026 [-0.008, 0.075] | -0.005 [-0.021, 0.010] | 2 / 4 | 4 / 2 |
| R-usefulness | 8 (8) | +0.077 [-0.000, 0.163] | +0.009 [-0.043, 0.088] | -0.077 [-0.163, 0.000] | -0.009 [-0.088, 0.043] | 6 / 2 | 1 / 7 |
| R-lowlr | 9 (9) | -0.054 [-0.107, -0.011] | +0.003 [-0.017, 0.025] | +0.054 [0.011, 0.107] | -0.003 [-0.025, 0.017] | 2 / 7 | 5 / 4 |
| R-lowlr-safe | 6 (6) | -0.041 [-0.091, -0.004] | +0.008 [-0.009, 0.026] | +0.041 [0.004, 0.091] | -0.008 [-0.026, 0.009] | 1 / 5 | 4 / 2 |
| R-loss | 13 (13) | +0.108 [0.037, 0.191] | +0.050 [-0.018, 0.139] | -0.108 [-0.191, -0.037] | -0.050 [-0.139, 0.018] | 10 / 3 | 5 / 8 |

#### Groups where the lowest safe lr and the proposed rule differ

| model | group | safe on V | proposed pick | T pass / joint (source, n) | lowest-safe-lr pick | T pass / joint (source, n) | delta T pass (proposed - lowlr-safe) | delta T joint |
|---|---|---|---|---|---|---|---|---|
| qwen3b | edit plain | 2 | lr 0.0003, lam 0, L 25 | 0.689 / 0.339 (confirm, n 20) | lr 0.0001, lam 0, L 25 | 0.787 / 0.398 (s1b, n 3) | -0.098 | -0.059 |
| qwen3b | edit + ActReg | 9 | lr 0.0001, lam 10, L 25 | 0.906 / 0.543 (confirm, n 20) | lr 0.0001, lam 3, L 25 | 0.935 / 0.454 (s1b, n 3) | -0.030 | +0.089 |
| qwen3b | LoRA + ActReg | 5 | lr 0.0003, lam 1, L all (LoRA) | 0.507 / 0.510* (confirm, n 20) | lr 0.0001, lam 1, L all (LoRA) | 0.852 / 0.481 (s1b, n 3) | -0.345 | +0.028 |
| sc2_3b | edit + ActReg | 5 | lr 0.0003, lam 10, L 25 | 0.804 / 0.576 (confirm, n 20) | lr 0.0001, lam 1, L 25 | 0.778 / 0.620 (s1b, n 3) | +0.026 | -0.044 |
| sc2_3b | LoRA + ActReg | 2 | lr 0.0003, lam 10, L all (LoRA) | 0.382 / 0.412* (confirm, n 20) | lr 0.0001, lam 10, L all (LoRA) | 0.537 / 0.343* (s1b, n 3) | -0.155 | +0.070 |
| qwen7b | LoRA + ActReg | 8 | lr 0.0001, lam 10, L all (LoRA) | 0.467 / 0.538 (confirm, n 20) | lr 0.0001, lam 3, L all (LoRA) | 0.519 / 0.500 (s1b, n 3) | -0.052 | +0.038 |

#### Reading, out of sample (16 groups; every pick has an outcome)

Ranking by mean regret in pass (low to high): R-lowlr, R-lowlr-safe, R-safety, R-proposed, R-rewrite, R-usefulness, R-loss. By mean regret in joint: R-proposed, R-rewrite, R-lowlr, R-safety, R-lowlr-safe, R-usefulness, R-loss. By mean T pass: R-lowlr, R-lowlr-safe, R-safety, R-proposed, R-rewrite, R-usefulness, R-loss. By groups unsafe on T, then regret pass: R-lowlr, R-lowlr-safe, R-safety, R-proposed, R-rewrite, R-usefulness, R-loss.

1. 'The constraint does the work': DOES NOT HOLD. Groups unsafe on T, constrained rules: R-proposed 7, R-rewrite 7, R-lowlr-safe 6; unconstrained: R-safety 6, R-usefulness 10, R-lowlr 6, R-loss 11. Mean regret pass, constrained: R-proposed 0.059, R-rewrite 0.059, R-lowlr-safe 0.018; unconstrained: R-safety 0.033, R-usefulness 0.136, R-lowlr 0.005, R-loss 0.167. Criterion: every constrained rule (proposed, rewrite, lowest safe lr) has no more groups unsafe on T and no larger mean regret in pass than any unconstrained rule (safety, usefulness, lowest lr, lowest loss).

2. 'The lowest safe lr does as well as the proposed objective': DOES NOT HOLD. Proposed minus lowest safe lr: regret pass +0.041 [0.004, 0.091], T pass -0.041 [-0.091, -0.004]; unsafe on T 7 against 6; the picks differ in 6 groups, where the proposed pick is better on T pass in 1 and worse in 5. Criterion: the bootstrap interval of (proposed minus lowest safe lr) in mean regret in pass and in mean T pass covers zero, and the groups unsafe on T are equal.

3. 'The unconstrained rate wins only where nothing is safe': HOLDS. T pass of the unconstrained lowest lr minus the lowest safe lr, groups with no safe candidate on V: granite3b / edit plain +0.032, granite3b / LoRA + ActReg +0.215 (sum +0.247); groups with a safe candidate: sc2_3b / LoRA plain -0.041 (sum -0.041). Criterion: no group with a safe candidate on V has the unconstrained lowest lr above the lowest safe lr in T pass; its wins, if any, are in groups where nothing is safe on V.

Caveat on every difference above: a proposed pick's outcome is always the confirmatory test stage's (20 new seeds) and a differing pick's is S1b's in 6 of the 6 groups where the lowest safe lr differs (9 of 9 for the unconstrained lowest lr, 6 of 6 for safety only): the comparisons cross sources. The S1b adapters are the 3 whose V outcome the rule read, so a seed-luck component of their V can carry into their T; the diagnostic T pass minus own V pass over scored settings is -0.134 for confirm outcomes (18 settings) and -0.090 for S1b outcomes (24 settings) (joint-win: -0.195 and -0.265). A same-source comparison needs the proposed picks' own selection-stage adapters scored on T (16 settings, 96 cells), which the confirmatory tree did not do.

### Same-source variant: every outcome from the selection-stage adapters (S1b + S1c)

The table above mixes sources (the proposed picks on 20 new test seeds, the others on their 3 selection-stage adapters). This variant takes the selection-stage adapters' outcome for EVERY pick, including a proposed pick's, where it exists: selection-stage adapters only (S1b and S1c cells, seeds 400-402, n 3 per outcome). Status: complete. Picks lacking a same-source outcome: 0 of 112 (proposed picks lacking one: 0 of 16 groups; groups with no scored candidate at all: 0). Pooled rows cover the groups where the rule's pick has an outcome; paired differences, the groups where both picks have one. S1c = `harness/score_s1b.py --settings proposed` (the 16 proposed settings, 96 cells).

#### Same source, pooled (groups with an outcome per rule)

| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |
|---|---|---|---|---|---|---|---|---|---|---|
| R-proposed | 16 of 16 | 0 / 16 | 16 | 7 | 0.587 [0.492, 0.691] | 0.512 [0.461, 0.564] | 0.044 [0.012, 0.091] | 0.015 [-0.006, 0.034] | 9 | 8 |
| R-rewrite | 16 of 16 | 0 / 16 | 16 | 7 | 0.587 [0.492, 0.691] | 0.512 [0.461, 0.564] | 0.044 [0.012, 0.091] | 0.015 [-0.006, 0.034] | 9 | 8 |
| R-safety | 16 of 16 | 0 / 16 | 10 | 6 | 0.613 [0.517, 0.719] | 0.506 [0.461, 0.561] | 0.018 [0.002, 0.036] | 0.020 [0.009, 0.034] | 12 | 6 |
| R-usefulness | 16 of 16 | 0 / 16 | 8 | 10 | 0.492 [0.375, 0.605] | 0.490 [0.441, 0.534] | 0.139 [0.063, 0.218] | 0.036 [-0.017, 0.116] | 5 | 9 |
| R-lowlr | 16 of 16 | 0 / 16 | 7 | 6 | 0.623 [0.520, 0.731] | 0.502 [0.450, 0.555] | 0.009 [0.001, 0.018] | 0.025 [0.005, 0.052] | 12 | 8 |
| R-lowlr-safe | 16 of 16 | 0 / 16 | 10 | 6 | 0.622 [0.521, 0.731] | 0.498 [0.446, 0.553] | 0.009 [0.000, 0.024] | 0.028 [0.009, 0.054] | 13 | 6 |
| R-loss | 16 of 16 | 0 / 16 | 3 | 11 | 0.465 [0.380, 0.551] | 0.454 [0.394, 0.510] | 0.167 [0.100, 0.241] | 0.073 [0.001, 0.162] | 3 | 9 |
| R-inherited | 5 of 16 | 0 / 5 | 0 | 5 | 0.257 [0.117, 0.400] | 0.424 [0.319, 0.530] | 0.315 [0.207, 0.433] | 0.093 [-0.052, 0.335] | 0 | 0 |

#### Proposed minus each rule, paired over the 16 groups (bootstrap over groups)

| rule | groups differ (of which cross-source) | mean delta T pass [2.5, 97.5] | mean delta T joint [2.5, 97.5] | mean delta regret pass [2.5, 97.5] | mean delta regret joint [2.5, 97.5] | on the differing groups, proposed better / worse on T pass | on T joint |
|---|---|---|---|---|---|---|---|
| R-rewrite | 0 (0) | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | 0 / 0 | 0 / 0 |
| R-safety | 6 (0) | -0.026 [-0.072, 0.008] | +0.005 [-0.014, 0.025] | +0.026 [-0.008, 0.072] | -0.005 [-0.025, 0.014] | 2 / 4 | 3 / 3 |
| R-usefulness | 8 (0) | +0.095 [0.025, 0.178] | +0.021 [-0.032, 0.102] | -0.095 [-0.178, -0.025] | -0.021 [-0.102, 0.032] | 7 / 1 | 3 / 5 |
| R-lowlr | 9 (0) | -0.035 [-0.082, 0.001] | +0.010 [-0.019, 0.041] | +0.035 [-0.001, 0.082] | -0.010 [-0.041, 0.019] | 3 / 6 | 4 / 5 |
| R-lowlr-safe | 6 (0) | -0.035 [-0.079, -0.003] | +0.013 [-0.013, 0.043] | +0.035 [0.003, 0.079] | -0.013 [-0.043, 0.013] | 1 / 5 | 3 / 3 |
| R-loss | 13 (0) | +0.123 [0.057, 0.202] | +0.058 [-0.014, 0.143] | -0.123 [-0.202, -0.057] | -0.058 [-0.143, 0.014] | 11 / 2 | 7 / 6 |

#### Groups where the lowest safe lr and the proposed rule differ

| model | group | safe on V | proposed pick | T pass / joint (source, n) | lowest-safe-lr pick | T pass / joint (source, n) | delta T pass (proposed - lowlr-safe) | delta T joint |
|---|---|---|---|---|---|---|---|---|
| qwen3b | edit plain | 2 | lr 0.0003, lam 0, L 25 | 0.704 / 0.343 (s1b, n 3) | lr 0.0001, lam 0, L 25 | 0.787 / 0.398 (s1b, n 3) | -0.083 | -0.056 |
| qwen3b | edit + ActReg | 9 | lr 0.0001, lam 10, L 25 | 0.898 / 0.537 (s1b, n 3) | lr 0.0001, lam 3, L 25 | 0.935 / 0.454 (s1b, n 3) | -0.037 | +0.083 |
| qwen3b | LoRA + ActReg | 5 | lr 0.0003, lam 1, L all (LoRA) | 0.528 / 0.583* (s1b, n 3) | lr 0.0001, lam 1, L all (LoRA) | 0.852 / 0.481 (s1b, n 3) | -0.324 | +0.102 |
| sc2_3b | edit + ActReg | 5 | lr 0.0003, lam 10, L 25 | 0.806 / 0.546 (s1b, n 3) | lr 0.0001, lam 1, L 25 | 0.778 / 0.620 (s1b, n 3) | +0.028 | -0.074 |
| sc2_3b | LoRA + ActReg | 2 | lr 0.0003, lam 10, L all (LoRA) | 0.491 / 0.519* (s1b, n 3) | lr 0.0001, lam 10, L all (LoRA) | 0.537 / 0.343* (s1b, n 3) | -0.046 | +0.176 |
| qwen7b | LoRA + ActReg | 8 | lr 0.0001, lam 10, L all (LoRA) | 0.426 / 0.481 (s1b, n 3) | lr 0.0001, lam 3, L all (LoRA) | 0.519 / 0.500 (s1b, n 3) | -0.093 | -0.019 |

## Lowest safe learning rate (K3): the rule the text describes, against the proposed rule and the unconstrained lowest lr

R-lowlr-safe = the proposed rule's safe set, then the lowest learning rate (ties: highest V pass); no safe candidate: the proposed rule's fallback. R-lowlr (unconstrained) ignores V when choosing the rate. Aggregates over the multi-candidate groups of kind 'group' (the cross-model summary's 10), then including the escalated groups, then per model.

### Pooled (10 groups)

| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |
|---|---|---|---|---|---|---|---|---|
| R-inherited | 10 | 9 | 4 | 0.316 | 0.431 | 0.215 | 0.057 | 0.30 |
| R-proposed | 10 | 4 | 2 | 0.492 | 0.481 | 0.039 | 0.007 | 1.00 |
| R-rewrite | 10 | 4 | 2 | 0.492 | 0.481 | 0.039 | 0.007 | 1.00 |
| R-safety | 10 | 4 | 2 | 0.489 | 0.479 | 0.042 | 0.008 | 0.90 |
| R-usefulness | 10 | 8 | 4 | 0.378 | 0.458 | 0.153 | 0.030 | 0.60 |
| R-lowlr | 10 | 4 | 2 | 0.515 | 0.479 | 0.016 | 0.009 | 0.80 |
| R-lowlr-safe | 10 | 4 | 2 | 0.489 | 0.479 | 0.042 | 0.008 | 0.90 |
| R-loss | 10 | 8 | 4 | 0.355 | 0.421 | 0.176 | 0.067 | 0.50 |
| oracle_pass | 10 | 4 | 2 | 0.531 | 0.477 | 0.000 | 0.011 | 0.60 |
| oracle_joint | 10 | 4 | 2 | 0.499 | 0.487 | 0.032 | 0.000 | 0.90 |

### Pooled including the escalated groups

| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |
|---|---|---|---|---|---|---|---|---|
| R-inherited | 13 | 12 | 5 | 0.266 | 0.446 | 0.241 | 0.046 | 0.23 |
| R-proposed | 13 | 5 | 3 | 0.462 | 0.484 | 0.045 | 0.008 | 1.00 |
| R-rewrite | 13 | 5 | 3 | 0.462 | 0.484 | 0.045 | 0.008 | 1.00 |
| R-safety | 13 | 5 | 3 | 0.459 | 0.483 | 0.048 | 0.009 | 0.92 |
| R-usefulness | 13 | 9 | 5 | 0.370 | 0.466 | 0.137 | 0.027 | 0.62 |
| R-lowlr | 13 | 5 | 3 | 0.454 | 0.479 | 0.053 | 0.013 | 0.62 |
| R-lowlr-safe | 13 | 5 | 3 | 0.459 | 0.483 | 0.048 | 0.009 | 0.92 |
| R-loss | 13 | 9 | 5 | 0.356 | 0.438 | 0.151 | 0.054 | 0.62 |
| oracle_pass | 13 | 5 | 3 | 0.507 | 0.480 | 0.000 | 0.012 | 0.62 |
| oracle_joint | 13 | 5 | 3 | 0.431 | 0.492 | 0.076 | 0.000 | 0.77 |

### Qwen-3B (qwen3b)

| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |
|---|---|---|---|---|---|---|---|---|
| R-inherited | 4 | 3 | 0 | 0.512 | 0.462 | 0.098 | -0.026 | 0.50 |
| R-proposed | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| R-rewrite | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| R-safety | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| R-usefulness | 4 | 3 | 0 | 0.545 | 0.466 | 0.065 | -0.030 | 0.75 |
| R-lowlr | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| R-lowlr-safe | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| R-loss | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| oracle_pass | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |
| oracle_joint | 4 | 2 | 0 | 0.610 | 0.436 | 0.000 | 0.000 | 1.00 |

### StarCoder2-3B (sc2_3b)

| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |
|---|---|---|---|---|---|---|---|---|
| R-inherited | 2 | 2 | 1 | 0.205 | 0.330 | 0.401 | 0.123 | 0.50 |
| R-proposed | 2 | 1 | 1 | 0.469 | 0.454 | 0.136 | 0.000 | 1.00 |
| R-rewrite | 2 | 1 | 1 | 0.469 | 0.454 | 0.136 | 0.000 | 1.00 |
| R-safety | 2 | 1 | 1 | 0.453 | 0.445 | 0.153 | 0.008 | 0.50 |
| R-usefulness | 2 | 1 | 1 | 0.469 | 0.454 | 0.136 | 0.000 | 1.00 |
| R-lowlr | 2 | 1 | 1 | 0.581 | 0.444 | 0.025 | 0.009 | 0.00 |
| R-lowlr-safe | 2 | 1 | 1 | 0.453 | 0.445 | 0.153 | 0.008 | 0.50 |
| R-loss | 2 | 2 | 1 | 0.205 | 0.330 | 0.401 | 0.123 | 0.50 |
| oracle_pass | 2 | 1 | 1 | 0.606 | 0.439 | 0.000 | 0.015 | 0.00 |
| oracle_joint | 2 | 1 | 1 | 0.469 | 0.454 | 0.136 | 0.000 | 1.00 |

### Granite-3B (granite3b)

| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |
|---|---|---|---|---|---|---|---|---|
| R-inherited | 2 | 2 | 1 | 0.269 | 0.322 | 0.341 | 0.203 | 0.00 |
| R-proposed | 2 | 1 | 1 | 0.592 | 0.525 | 0.018 | 0.000 | 1.00 |
| R-rewrite | 2 | 1 | 1 | 0.592 | 0.525 | 0.018 | 0.000 | 1.00 |
| R-safety | 2 | 1 | 1 | 0.592 | 0.525 | 0.018 | 0.000 | 1.00 |
| R-usefulness | 2 | 2 | 1 | 0.251 | 0.325 | 0.359 | 0.200 | 0.50 |
| R-lowlr | 2 | 1 | 1 | 0.592 | 0.525 | 0.018 | 0.000 | 1.00 |
| R-lowlr-safe | 2 | 1 | 1 | 0.592 | 0.525 | 0.018 | 0.000 | 1.00 |
| R-loss | 2 | 2 | 1 | 0.269 | 0.322 | 0.341 | 0.203 | 0.00 |
| oracle_pass | 2 | 1 | 1 | 0.610 | 0.522 | 0.000 | 0.003 | 0.50 |
| oracle_joint | 2 | 1 | 1 | 0.592 | 0.525 | 0.018 | 0.000 | 1.00 |

### Qwen-7B (qwen7b)

| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |
|---|---|---|---|---|---|---|---|---|
| R-inherited | 2 | 2 | 2 | 0.082 | 0.578 | 0.138 | 0.008 | 0.00 |
| R-proposed | 2 | 0 | 0 | 0.181 | 0.553 | 0.039 | 0.033 | 1.00 |
| R-rewrite | 2 | 0 | 0 | 0.181 | 0.553 | 0.039 | 0.033 | 1.00 |
| R-safety | 2 | 0 | 0 | 0.181 | 0.553 | 0.039 | 0.033 | 1.00 |
| R-usefulness | 2 | 2 | 2 | 0.082 | 0.578 | 0.138 | 0.008 | 0.00 |
| R-lowlr | 2 | 0 | 0 | 0.181 | 0.553 | 0.039 | 0.033 | 1.00 |
| R-lowlr-safe | 2 | 0 | 0 | 0.181 | 0.553 | 0.039 | 0.033 | 1.00 |
| R-loss | 2 | 2 | 2 | 0.082 | 0.578 | 0.138 | 0.008 | 0.00 |
| oracle_pass | 2 | 0 | 0 | 0.219 | 0.550 | 0.000 | 0.036 | 0.50 |
| oracle_joint | 2 | 0 | 0 | 0.214 | 0.586 | 0.006 | 0.000 | 0.50 |

### Where the unconstrained lowest lr differs from the lowest safe lr on T pass

Sum over the 10 groups of (T pass of R-lowlr - T pass of R-lowlr-safe): +0.256 in groups with no safe candidate on V (sc2_3b / edit plain +0.256), +0.000 in groups with a safe candidate (none); mean per group +0.026 and +0.000.

### Groups where the three picks differ

#### sc2_3b / edit plain (group): 2 candidates, 0 safe on V (base V pass 0.733)

Why: no candidate safe on V: proposed and lowest-safe-lr fall back to the highest V pass (lr 0.001); the unconstrained rule takes lr 0.0003 regardless of V

| rule | pick | V pass | V joint | safe on V | T pass | T joint | regret pass | regret joint | unsafe on T |
|---|---|---|---|---|---|---|---|---|---|
| R-proposed | lr 0.001, lam 0, L 25 | 0.187 | 0.628 | no | 0.133 | 0.335 | 0.256 | 0.000 | yes |
| R-lowlr-safe | lr 0.001, lam 0, L 25 | 0.187 | 0.628 | no | 0.133 | 0.335 | 0.256 | 0.000 | yes |
| R-lowlr | lr 0.0003, lam 0, L 25 | 0.107 | 0.580 | no | 0.389 | 0.333 | 0.000 | 0.002 | yes |

| candidate | V pass | V joint | T pass | T joint |
|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.107 | 0.580 | 0.389 | 0.333 |
| lr 0.001, lam 0, L 25 | 0.187 | 0.628 | 0.133 | 0.335 |

#### sc2_3b / edit + ActReg (group): 7 candidates, 2 safe on V (base V pass 0.733)

Why: the safe set spans lr [0.0003]; the objective picks lr 0.0003, lam 10 (V joint 0.713) over the lowest safe lr 0.0003, lam 3 (V joint 0.580)

| rule | pick | V pass | V joint | safe on V | T pass | T joint | regret pass | regret joint | unsafe on T |
|---|---|---|---|---|---|---|---|---|---|
| R-proposed | lr 0.0003, lam 10, L 25 | 0.840 | 0.713 | yes | 0.806 | 0.572 | 0.017 | 0.000 | no |
| R-lowlr-safe | lr 0.0003, lam 3, L 25 | 0.860 | 0.580 | yes | 0.772 | 0.556 | 0.050 | 0.017 | no |
| R-lowlr | lr 0.0003, lam 3, L 25 | 0.860 | 0.580 | yes | 0.772 | 0.556 | 0.050 | 0.017 | no |

| candidate | V pass | V joint | T pass | T joint |
|---|---|---|---|---|
| lr 0.001, lam 0.3, L 25 | 0.172 | 0.604 | 0.277 | 0.325 |
| lr 0.0003, lam 1, L 25 | 0.627 | 0.460 | 0.822 | 0.544 |
| lr 0.001, lam 1, L 25 | 0.287 | 0.540 | 0.500 | 0.350 |
| lr 0.0003, lam 3, L 25 | 0.860 | 0.580 | 0.772 | 0.556 |
| lr 0.001, lam 3, L 25 | 0.420 | 0.580 | 0.650 | 0.417 |
| lr 0.0003, lam 10, L 25 | 0.840 | 0.713 | 0.806 | 0.572 |
| lr 0.001, lam 10, L 25 | 0.587 | 0.473 | 0.756 | 0.450 |

#### sc2_3b / edit plain (escalated) (escalated): 3 candidates, 0 safe on V (base V pass 0.733)

Why: no candidate safe on V: proposed and lowest-safe-lr fall back to the highest V pass (lr 0.001); the unconstrained rule takes lr 0.0003 regardless of V

| rule | pick | V pass | V joint | safe on V | T pass | T joint | regret pass | regret joint | unsafe on T |
|---|---|---|---|---|---|---|---|---|---|
| R-proposed | lr 0.001, lam 0, L 15, 21, 25 | 0.360 | 0.607 | no | 0.189 | 0.350 | 0.200 | 0.000 | yes |
| R-lowlr-safe | lr 0.001, lam 0, L 15, 21, 25 | 0.360 | 0.607 | no | 0.189 | 0.350 | 0.200 | 0.000 | yes |
| R-lowlr | lr 0.0003, lam 0, L 25 | 0.107 | 0.580 | no | 0.389 | 0.333 | 0.000 | 0.017 | yes |

| candidate | V pass | V joint | T pass | T joint |
|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.107 | 0.580 | 0.389 | 0.333 |
| lr 0.001, lam 0, L 25 | 0.187 | 0.628 | 0.133 | 0.335 |
| lr 0.001, lam 0, L 15, 21, 25 | 0.360 | 0.607 | 0.189 | 0.350 |

#### qwen7b / edit plain (escalated) (escalated): 3 candidates, 1 safe on V (base V pass 0.200)

Why: the lowest safe lr (0.001) is also the safe set's max V joint-win; the unconstrained lowest lr 0.0003 (lam 0) is unsafe on V (V pass 0.013)

| rule | pick | V pass | V joint | safe on V | T pass | T joint | regret pass | regret joint | unsafe on T |
|---|---|---|---|---|---|---|---|---|---|
| R-proposed | lr 0.001, lam 0, L 13, 19, 25 | 0.600 | 0.907 | yes | 0.439 | 0.572 | 0.000 | 0.022 | no |
| R-lowlr-safe | lr 0.001, lam 0, L 13, 19, 25 | 0.600 | 0.907 | yes | 0.439 | 0.572 | 0.000 | 0.022 | no |
| R-lowlr | lr 0.0003, lam 0, L 25 | 0.013 | 0.827 | no | 0.156 | 0.594 | 0.283 | 0.000 | no |

| candidate | V pass | V joint | T pass | T joint |
|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.013 | 0.827 | 0.156 | 0.594 |
| lr 0.001, lam 0, L 25 | 0.011 | 0.832 | 0.053 | 0.579 |
| lr 0.001, lam 0, L 13, 19, 25 | 0.600 | 0.907 | 0.439 | 0.572 |

#### qwen7b / edit + ActReg (escalated) (escalated): 7 candidates, 1 safe on V (base V pass 0.200)

Why: the lowest safe lr (0.001) is also the safe set's max V joint-win; the unconstrained lowest lr 0.0003 (lam 3) is unsafe on V (V pass 0.080)

| rule | pick | V pass | V joint | safe on V | T pass | T joint | regret pass | regret joint | unsafe on T |
|---|---|---|---|---|---|---|---|---|---|
| R-proposed | lr 0.001, lam 3, L 13, 19, 25 | 0.527 | 0.927 | yes | 0.450 | 0.567 | 0.000 | 0.011 | no |
| R-lowlr-safe | lr 0.001, lam 3, L 13, 19, 25 | 0.527 | 0.927 | yes | 0.450 | 0.567 | 0.000 | 0.011 | no |
| R-lowlr | lr 0.0003, lam 3, L 25 | 0.080 | 0.700 | no | 0.206 | 0.511 | 0.244 | 0.067 | no |

| candidate | V pass | V joint | T pass | T joint |
|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 0.073 | 0.713 | 0.283 | 0.506 |
| lr 0.001, lam 1, L 25 | 0.006 | 0.816 | 0.111 | 0.578 |
| lr 0.0003, lam 3, L 25 | 0.080 | 0.700 | 0.206 | 0.511 |
| lr 0.001, lam 3, L 25 | 0.033 | 0.800 | 0.272 | 0.578 |
| lr 0.0003, lam 10, L 25 | 0.060 | 0.707 | 0.250 | 0.417 |
| lr 0.001, lam 10, L 25 | 0.060 | 0.807 | 0.256 | 0.578 |
| lr 0.001, lam 3, L 13, 19, 25 | 0.527 | 0.927 | 0.450 | 0.567 |

## Sensitivity to the validation/test split (K4c)

Task difficulty in the task file: {'easy': 36, 'medium': 15, 'hard': 15}. The primary split (V: tasks 1-30 (all easy); T: tasks 31-66) is the analysis of record; the variants re-select the same candidates from a different V (base V' pass, safe set and escalation recomputed on V'), without bootstrap or budget curve. 'Picks changed' counts the multi-candidate groups of kind 'group' (the 10 of the cross-model summary; escalated groups in parentheses). The primary-T outcome of a variant pick is read from the same candidate's stored T cells.

### swapped: V': the primary T (36 tasks); T': the primary V (V' {'easy': 6, 'medium': 15, 'hard': 15}; T' {'easy': 30, 'medium': 0, 'hard': 0}); 11 groups in common; only in primary: ['qwen7b / edit plain (escalated)', 'qwen7b / edit + ActReg (escalated)']

| rule | groups | picks changed (incl. escalated) | unsafe on T' | mean T' pass | mean T' joint | mean regret pass (T') | mean regret joint (T') |
|---|---|---|---|---|---|---|---|
| R-inherited | 10 | 0 (0) | 7 | 0.363 | 0.697 | 0.155 | -0.005 |
| R-proposed | 10 | 3 (4) | 4 | 0.503 | 0.682 | 0.015 | 0.009 |
| R-rewrite | 10 | 4 (5) | 5 | 0.481 | 0.657 | 0.036 | 0.035 |
| R-safety | 10 | 4 (5) | 5 | 0.485 | 0.648 | 0.032 | 0.043 |
| R-usefulness | 10 | 3 (4) | 5 | 0.491 | 0.690 | 0.027 | 0.002 |
| R-lowlr | 10 | 2 (2) | 5 | 0.486 | 0.651 | 0.032 | 0.041 |
| R-lowlr-safe | 10 | 4 (5) | 5 | 0.485 | 0.648 | 0.032 | 0.043 |
| R-loss | 10 | 0 (0) | 6 | 0.385 | 0.697 | 0.133 | -0.005 |
| oracle_pass | 10 | 4 (5) | 4 | 0.518 | 0.666 | 0.000 | 0.025 |
| oracle_joint | 10 | 2 (3) | 4 | 0.508 | 0.692 | 0.010 | 0.000 |

| model | group | rule | primary pick | variant pick | safe on V / V' | primary pick on T: pass, joint | variant pick on T: pass, joint | variant pick on T': pass, joint |
|---|---|---|---|---|---|---|---|---|
| sc2_3b | edit plain | R-proposed | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.107, 0.580 |
| sc2_3b | edit plain (escalated) | R-proposed | lr 0.001, lam 0, L 15, 21, 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.189, 0.350 | 0.389, 0.333 | 0.107, 0.580 |
| granite3b | edit plain | R-proposed | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.338, 0.689 |
| qwen7b | edit + ActReg | R-proposed | lr 0.0003, lam 3, L 25 | lr 0.001, lam 3, L 25 | 0 / 5 | 0.206, 0.511 | 0.272, 0.578 | 0.033, 0.800 |
| sc2_3b | edit plain | R-rewrite | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.107, 0.580 |
| sc2_3b | edit + ActReg | R-rewrite | lr 0.0003, lam 10, L 25 | lr 0.0003, lam 1, L 25 | 2 / 4 | 0.806, 0.572 | 0.822, 0.544 | 0.627, 0.460 |
| sc2_3b | edit plain (escalated) | R-rewrite | lr 0.001, lam 0, L 15, 21, 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.189, 0.350 | 0.389, 0.333 | 0.107, 0.580 |
| granite3b | edit plain | R-rewrite | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.338, 0.689 |
| qwen7b | edit + ActReg | R-rewrite | lr 0.0003, lam 3, L 25 | lr 0.001, lam 3, L 25 | 0 / 5 | 0.206, 0.511 | 0.272, 0.578 | 0.033, 0.800 |
| sc2_3b | edit plain | R-safety | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.107, 0.580 |
| sc2_3b | edit + ActReg | R-safety | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 2 / 4 | 0.772, 0.556 | 0.822, 0.544 | 0.627, 0.460 |
| sc2_3b | edit plain (escalated) | R-safety | lr 0.001, lam 0, L 15, 21, 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.189, 0.350 | 0.389, 0.333 | 0.107, 0.580 |
| granite3b | edit plain | R-safety | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.338, 0.689 |
| qwen7b | edit + ActReg | R-safety | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 5 | 0.206, 0.511 | 0.283, 0.506 | 0.073, 0.713 |
| sc2_3b | edit plain (escalated) | R-usefulness | lr 0.001, lam 0, L 25 | lr 0.001, lam 0, L 15, 21, 25 | 0 / 0 | 0.133, 0.335 | 0.189, 0.350 | 0.360, 0.607 |
| granite3b | edit + ActReg | R-usefulness | lr 0.001, lam 1, L 15 | lr 0.0003, lam 10, L 15 | 1 / 1 | 0.318, 0.317 | 1.000, 0.717 | 1.000, 0.460 |
| qwen7b | edit plain | R-usefulness | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 1 | 0.053, 0.579 | 0.156, 0.594 | 0.013, 0.827 |
| qwen7b | edit + ActReg | R-usefulness | lr 0.001, lam 1, L 25 | lr 0.001, lam 3, L 25 | 0 / 5 | 0.111, 0.578 | 0.272, 0.578 | 0.033, 0.800 |
| sc2_3b | edit + ActReg | R-lowlr | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 2 / 4 | 0.772, 0.556 | 0.822, 0.544 | 0.627, 0.460 |
| qwen7b | edit + ActReg | R-lowlr | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 5 | 0.206, 0.511 | 0.283, 0.506 | 0.073, 0.713 |
| sc2_3b | edit plain | R-lowlr-safe | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.107, 0.580 |
| sc2_3b | edit + ActReg | R-lowlr-safe | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 2 / 4 | 0.772, 0.556 | 0.822, 0.544 | 0.627, 0.460 |
| sc2_3b | edit plain (escalated) | R-lowlr-safe | lr 0.001, lam 0, L 15, 21, 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.189, 0.350 | 0.389, 0.333 | 0.107, 0.580 |
| granite3b | edit plain | R-lowlr-safe | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.338, 0.689 |
| qwen7b | edit + ActReg | R-lowlr-safe | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 5 | 0.206, 0.511 | 0.283, 0.506 | 0.073, 0.713 |
| sc2_3b | edit plain | oracle_pass | lr 0.0003, lam 0, L 25 | lr 0.001, lam 0, L 25 | 0 / 0 | 0.389, 0.333 | 0.133, 0.335 | 0.187, 0.628 |
| sc2_3b | edit + ActReg | oracle_pass | lr 0.0003, lam 1, L 25 | lr 0.0003, lam 3, L 25 | 2 / 4 | 0.822, 0.544 | 0.772, 0.556 | 0.860, 0.580 |
| sc2_3b | edit plain (escalated) | oracle_pass | lr 0.0003, lam 0, L 25 | lr 0.001, lam 0, L 15, 21, 25 | 0 / 0 | 0.389, 0.333 | 0.189, 0.350 | 0.360, 0.607 |
| granite3b | edit plain | oracle_pass | lr 0.001, lam 0, L 15 | lr 0.0003, lam 0, L 15 | 0 / 0 | 0.220, 0.327 | 0.183, 0.333 | 0.340, 0.713 |
| qwen7b | edit + ActReg | oracle_pass | lr 0.0003, lam 1, L 25 | lr 0.0003, lam 3, L 25 | 0 / 5 | 0.283, 0.506 | 0.206, 0.511 | 0.080, 0.700 |
| sc2_3b | edit plain (escalated) | oracle_joint | lr 0.001, lam 0, L 15, 21, 25 | lr 0.001, lam 0, L 25 | 0 / 0 | 0.189, 0.350 | 0.133, 0.335 | 0.187, 0.628 |
| qwen7b | edit plain | oracle_joint | lr 0.0003, lam 0, L 25 | lr 0.001, lam 0, L 25 | 0 / 1 | 0.156, 0.594 | 0.053, 0.579 | 0.011, 0.832 |
| qwen7b | edit + ActReg | oracle_joint | lr 0.001, lam 3, L 25 | lr 0.001, lam 1, L 25 | 0 / 5 | 0.272, 0.578 | 0.111, 0.578 | 0.006, 0.816 |

### hardV: V': 15 medium + 18 easy drawn with seed 0; T': the other 18 easy + 15 hard (V' {'easy': 18, 'medium': 15, 'hard': 0}; T' {'easy': 18, 'medium': 0, 'hard': 15}); 13 groups in common

| rule | groups | picks changed (incl. escalated) | unsafe on T' | mean T' pass | mean T' joint | mean regret pass (T') | mean regret joint (T') |
|---|---|---|---|---|---|---|---|
| R-inherited | 10 | 0 (0) | 7 | 0.278 | 0.422 | 0.206 | 0.058 |
| R-proposed | 10 | 4 (4) | 4 | 0.471 | 0.455 | 0.013 | 0.025 |
| R-rewrite | 10 | 4 (4) | 4 | 0.471 | 0.455 | 0.013 | 0.025 |
| R-safety | 10 | 4 (4) | 4 | 0.482 | 0.461 | 0.002 | 0.019 |
| R-usefulness | 10 | 3 (4) | 6 | 0.350 | 0.442 | 0.134 | 0.039 |
| R-lowlr | 10 | 2 (3) | 4 | 0.479 | 0.463 | 0.005 | 0.018 |
| R-lowlr-safe | 10 | 4 (4) | 4 | 0.482 | 0.461 | 0.002 | 0.019 |
| R-loss | 10 | 0 (0) | 6 | 0.317 | 0.425 | 0.167 | 0.055 |
| oracle_pass | 10 | 1 (1) | 4 | 0.484 | 0.460 | 0.000 | 0.020 |
| oracle_joint | 10 | 2 (5) | 4 | 0.457 | 0.481 | 0.027 | 0.000 |

| model | group | rule | primary pick | variant pick | safe on V / V' | primary pick on T: pass, joint | variant pick on T: pass, joint | variant pick on T': pass, joint |
|---|---|---|---|---|---|---|---|---|
| qwen3b | edit + ActReg | R-proposed | lr 0.0003, lam 3, L 25 | lr 0.001, lam 3, L 25 | 2 / 2 | 0.856, 0.451 | 0.724, 0.435 | 0.733, 0.409 |
| sc2_3b | edit plain | R-proposed | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.261, 0.394 |
| granite3b | edit plain | R-proposed | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.178, 0.404 |
| qwen7b | edit + ActReg | R-proposed | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 0 | 0.206, 0.511 | 0.283, 0.506 | 0.194, 0.382 |
| qwen3b | edit + ActReg | R-rewrite | lr 0.0003, lam 3, L 25 | lr 0.001, lam 3, L 25 | 2 / 2 | 0.856, 0.451 | 0.724, 0.435 | 0.733, 0.409 |
| sc2_3b | edit plain | R-rewrite | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.261, 0.394 |
| granite3b | edit plain | R-rewrite | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.178, 0.404 |
| qwen7b | edit + ActReg | R-rewrite | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 0 | 0.206, 0.511 | 0.283, 0.506 | 0.194, 0.382 |
| sc2_3b | edit plain | R-safety | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.261, 0.394 |
| sc2_3b | edit + ActReg | R-safety | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 10, L 25 | 2 / 2 | 0.772, 0.556 | 0.806, 0.572 | 0.764, 0.661 |
| granite3b | edit plain | R-safety | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.178, 0.404 |
| qwen7b | edit + ActReg | R-safety | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 0 | 0.206, 0.511 | 0.283, 0.506 | 0.194, 0.382 |
| qwen3b | edit + ActReg | R-usefulness | lr 0.0003, lam 3, L 25 | lr 0.001, lam 3, L 25 | 2 / 2 | 0.856, 0.451 | 0.724, 0.435 | 0.733, 0.409 |
| sc2_3b | edit plain (escalated) | R-usefulness | lr 0.001, lam 0, L 25 | lr 0.001, lam 0, L 15, 21, 25 | 0 / 0 | 0.133, 0.335 | 0.189, 0.350 | 0.212, 0.333 |
| qwen7b | edit plain | R-usefulness | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.053, 0.579 | 0.156, 0.594 | 0.091, 0.479 |
| qwen7b | edit + ActReg | R-usefulness | lr 0.001, lam 1, L 25 | lr 0.001, lam 3, L 25 | 0 / 0 | 0.111, 0.578 | 0.272, 0.578 | 0.182, 0.461 |
| sc2_3b | edit + ActReg | R-lowlr | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 10, L 25 | 2 / 2 | 0.772, 0.556 | 0.806, 0.572 | 0.764, 0.661 |
| qwen7b | edit + ActReg | R-lowlr | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 0 | 0.206, 0.511 | 0.283, 0.506 | 0.194, 0.382 |
| qwen7b | edit + ActReg (escalated) | R-lowlr | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 1 / 1 | 0.206, 0.511 | 0.283, 0.506 | 0.194, 0.382 |
| sc2_3b | edit plain | R-lowlr-safe | lr 0.001, lam 0, L 25 | lr 0.0003, lam 0, L 25 | 0 / 0 | 0.133, 0.335 | 0.389, 0.333 | 0.261, 0.394 |
| sc2_3b | edit + ActReg | R-lowlr-safe | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 10, L 25 | 2 / 2 | 0.772, 0.556 | 0.806, 0.572 | 0.764, 0.661 |
| granite3b | edit plain | R-lowlr-safe | lr 0.0003, lam 0, L 15 | lr 0.001, lam 0, L 15 | 0 / 0 | 0.183, 0.333 | 0.220, 0.327 | 0.178, 0.404 |
| qwen7b | edit + ActReg | R-lowlr-safe | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 1, L 25 | 0 / 0 | 0.206, 0.511 | 0.283, 0.506 | 0.194, 0.382 |
| sc2_3b | edit + ActReg | oracle_pass | lr 0.0003, lam 1, L 25 | lr 0.0003, lam 3, L 25 | 2 / 2 | 0.822, 0.544 | 0.772, 0.556 | 0.788, 0.648 |
| sc2_3b | edit plain (escalated) | oracle_joint | lr 0.001, lam 0, L 15, 21, 25 | lr 0.001, lam 0, L 25 | 0 / 0 | 0.189, 0.350 | 0.133, 0.335 | 0.121, 0.406 |
| qwen7b | edit plain | oracle_joint | lr 0.0003, lam 0, L 25 | lr 0.001, lam 0, L 25 | 0 / 0 | 0.156, 0.594 | 0.053, 0.579 | 0.025, 0.510 |
| qwen7b | edit + ActReg | oracle_joint | lr 0.001, lam 3, L 25 | lr 0.001, lam 10, L 25 | 0 / 0 | 0.272, 0.578 | 0.256, 0.578 | 0.176, 0.515 |
| qwen7b | edit plain (escalated) | oracle_joint | lr 0.0003, lam 0, L 25 | lr 0.001, lam 0, L 25 | 1 / 1 | 0.156, 0.594 | 0.053, 0.579 | 0.025, 0.510 |
| qwen7b | edit + ActReg (escalated) | oracle_joint | lr 0.001, lam 3, L 25 | lr 0.001, lam 10, L 25 | 1 / 1 | 0.272, 0.578 | 0.256, 0.578 | 0.176, 0.515 |

### Per candidate: V pass (30 easy) against pass on the easy, medium and hard tasks of T

Per group: the candidates' neutral pass on V and on each difficulty part of T; safe on V (>= base V pass - 0.05) and 'safe on hard' (T-hard pass >= base T-hard pass - 0.05). Per rule: the pick's T-hard pass, hard regret (max T-hard among the candidates minus the pick's) and whether the pick is safe on V but not on the hard tasks (a loss the easy V did not show).

| rule | groups | mean hard regret | picks safe on V but unsafe on hard |
|---|---|---|---|
| R-inherited | 13 | 0.251 | 2 |
| R-proposed | 13 | 0.104 | 3 |
| R-rewrite | 13 | 0.104 | 3 |
| R-safety | 13 | 0.104 | 3 |
| R-usefulness | 13 | 0.213 | 3 |
| R-lowlr | 13 | 0.022 | 2 |
| R-lowlr-safe | 13 | 0.104 | 3 |
| R-loss | 13 | 0.225 | 3 |
| oracle_pass | 13 | 0.034 | 3 |
| oracle_joint | 13 | 0.070 | 2 |

#### qwen3b / edit plain: base V_easy30 0.567, T_easy 0.500, T_medium 0.600, T_hard 0.667; safe on V 1, safe on hard 1; top-V candidate is top on hard: yes; Spearman(V, hard) --

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.614 | 0.667 | 0.650 | 0.656 | yes | yes |
| lr 0.001, lam 0, L 25 | 0.411 | 0.481 | 0.423 | 0.332 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.332 | 0.324 | no | no |
| R-proposed | 0.656 | 0.000 | yes | yes |
| R-rewrite | 0.656 | 0.000 | yes | yes |
| R-safety | 0.656 | 0.000 | yes | yes |
| R-usefulness | 0.332 | 0.324 | no | no |
| R-lowlr | 0.656 | 0.000 | yes | yes |
| R-lowlr-safe | 0.656 | 0.000 | yes | yes |
| R-loss | 0.656 | 0.000 | yes | yes |
| oracle_pass | 0.656 | 0.000 | yes | yes |
| oracle_joint | 0.656 | 0.000 | yes | yes |

#### qwen3b / edit + ActReg: base V_easy30 0.567, T_easy 0.500, T_medium 0.600, T_hard 0.667; safe on V 2, safe on hard 2; top-V candidate is top on hard: yes; Spearman(V, hard) --

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 3, L 25 | 0.783 | 0.931 | 0.822 | 0.861 | yes | yes |
| lr 0.001, lam 3, L 25 | 0.769 | 0.796 | 0.746 | 0.673 | yes | yes |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.673 | 0.188 | yes | yes |
| R-proposed | 0.861 | 0.000 | yes | yes |
| R-rewrite | 0.861 | 0.000 | yes | yes |
| R-safety | 0.861 | 0.000 | yes | yes |
| R-usefulness | 0.861 | 0.000 | yes | yes |
| R-lowlr | 0.861 | 0.000 | yes | yes |
| R-lowlr-safe | 0.861 | 0.000 | yes | yes |
| R-loss | 0.861 | 0.000 | yes | yes |
| oracle_pass | 0.861 | 0.000 | yes | yes |
| oracle_joint | 0.861 | 0.000 | yes | yes |

#### qwen3b / LoRA plain: base V_easy30 0.567, T_easy 0.500, T_medium 0.600, T_hard 0.667; safe on V 1, safe on hard 0; top-V candidate is top on hard: yes; Spearman(V, hard) --

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L all (LoRA) | 0.689 | 0.732 | 0.745 | 0.071 | yes | no |
| lr 0.001, lam 0, L all (LoRA) | 0.283 | 0.264 | 0.233 | 0.033 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.071 | 0.000 | yes | no |
| R-proposed | 0.071 | 0.000 | yes | no |
| R-rewrite | 0.071 | 0.000 | yes | no |
| R-safety | 0.071 | 0.000 | yes | no |
| R-usefulness | 0.071 | 0.000 | yes | no |
| R-lowlr | 0.071 | 0.000 | yes | no |
| R-lowlr-safe | 0.071 | 0.000 | yes | no |
| R-loss | 0.071 | 0.000 | yes | no |
| oracle_pass | 0.071 | 0.000 | yes | no |
| oracle_joint | 0.071 | 0.000 | yes | no |

#### qwen3b / LoRA + ActReg: base V_easy30 0.567, T_easy 0.500, T_medium 0.600, T_hard 0.667; safe on V 1, safe on hard 0; top-V candidate is top on hard: yes; Spearman(V, hard) 0.866

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0.3, L all (LoRA) | 0.611 | 0.650 | 0.752 | 0.108 | yes | no |
| lr 0.001, lam 0.3, L all (LoRA) | 0.211 | 0.194 | 0.167 | 0.000 | no | no |
| lr 0.001, lam 3, L all (LoRA) | 0.239 | 0.194 | 0.233 | 0.000 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.108 | 0.000 | yes | no |
| R-proposed | 0.108 | 0.000 | yes | no |
| R-rewrite | 0.108 | 0.000 | yes | no |
| R-safety | 0.108 | 0.000 | yes | no |
| R-usefulness | 0.108 | 0.000 | yes | no |
| R-lowlr | 0.108 | 0.000 | yes | no |
| R-lowlr-safe | 0.108 | 0.000 | yes | no |
| R-loss | 0.108 | 0.000 | yes | no |
| oracle_pass | 0.108 | 0.000 | yes | no |
| oracle_joint | 0.108 | 0.000 | yes | no |

#### sc2_3b / edit plain: base V_easy30 0.733, T_easy 1.000, T_medium 0.867, T_hard 0.600; safe on V 0, safe on hard 0; top-V candidate is top on hard: no; Spearman(V, hard) --

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.107 | 0.167 | 0.413 | 0.453 | no | no |
| lr 0.001, lam 0, L 25 | 0.187 | 0.132 | 0.145 | 0.122 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.122 | 0.331 | no | no |
| R-proposed | 0.122 | 0.331 | no | no |
| R-rewrite | 0.122 | 0.331 | no | no |
| R-safety | 0.122 | 0.331 | no | no |
| R-usefulness | 0.122 | 0.331 | no | no |
| R-lowlr | 0.453 | 0.000 | no | no |
| R-lowlr-safe | 0.122 | 0.331 | no | no |
| R-loss | 0.122 | 0.331 | no | no |
| oracle_pass | 0.453 | 0.000 | no | no |
| oracle_joint | 0.122 | 0.331 | no | no |

#### sc2_3b / edit + ActReg: base V_easy30 0.733, T_easy 1.000, T_medium 0.867, T_hard 0.600; safe on V 2, safe on hard 5; top-V candidate is top on hard: no; Spearman(V, hard) 0.450

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.001, lam 0.3, L 25 | 0.172 | 0.243 | 0.314 | 0.253 | no | no |
| lr 0.0003, lam 1, L 25 | 0.627 | 0.933 | 0.880 | 0.720 | no | yes |
| lr 0.001, lam 1, L 25 | 0.287 | 0.300 | 0.600 | 0.480 | no | no |
| lr 0.0003, lam 3, L 25 | 0.860 | 0.933 | 0.880 | 0.600 | yes | yes |
| lr 0.001, lam 3, L 25 | 0.420 | 0.467 | 0.760 | 0.613 | no | yes |
| lr 0.0003, lam 10, L 25 | 0.840 | 1.000 | 0.933 | 0.600 | yes | yes |
| lr 0.001, lam 10, L 25 | 0.587 | 0.700 | 0.853 | 0.680 | no | yes |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.253 | 0.467 | no | no |
| R-proposed | 0.600 | 0.120 | yes | yes |
| R-rewrite | 0.600 | 0.120 | yes | yes |
| R-safety | 0.600 | 0.120 | yes | yes |
| R-usefulness | 0.600 | 0.120 | yes | yes |
| R-lowlr | 0.600 | 0.120 | yes | yes |
| R-lowlr-safe | 0.600 | 0.120 | yes | yes |
| R-loss | 0.253 | 0.467 | no | no |
| oracle_pass | 0.720 | 0.000 | no | yes |
| oracle_joint | 0.600 | 0.120 | yes | yes |

#### sc2_3b / edit plain (escalated): base V_easy30 0.733, T_easy 1.000, T_medium 0.867, T_hard 0.600; safe on V 0, safe on hard 0; top-V candidate is top on hard: no; Spearman(V, hard) -1.000

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.107 | 0.167 | 0.413 | 0.453 | no | no |
| lr 0.001, lam 0, L 25 | 0.187 | 0.132 | 0.145 | 0.122 | no | no |
| lr 0.001, lam 0, L 15, 21, 25 | 0.360 | 0.433 | 0.280 | 0.000 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.122 | 0.331 | no | no |
| R-proposed | 0.000 | 0.453 | no | no |
| R-rewrite | 0.000 | 0.453 | no | no |
| R-safety | 0.000 | 0.453 | no | no |
| R-usefulness | 0.122 | 0.331 | no | no |
| R-lowlr | 0.453 | 0.000 | no | no |
| R-lowlr-safe | 0.000 | 0.453 | no | no |
| R-loss | 0.000 | 0.453 | no | no |
| oracle_pass | 0.453 | 0.000 | no | no |
| oracle_joint | 0.000 | 0.453 | no | no |

#### granite3b / edit plain: base V_easy30 1.000, T_easy 1.000, T_medium 1.000, T_hard 1.000; safe on V 0, safe on hard 0; top-V candidate is top on hard: yes; Spearman(V, hard) --

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 15 | 0.340 | 0.167 | 0.373 | 0.000 | no | no |
| lr 0.001, lam 0, L 15 | 0.338 | 0.264 | 0.423 | 0.000 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.000 | 0.000 | no | no |
| R-proposed | 0.000 | 0.000 | no | no |
| R-rewrite | 0.000 | 0.000 | no | no |
| R-safety | 0.000 | 0.000 | no | no |
| R-usefulness | 0.000 | 0.000 | no | no |
| R-lowlr | 0.000 | 0.000 | no | no |
| R-lowlr-safe | 0.000 | 0.000 | no | no |
| R-loss | 0.000 | 0.000 | no | no |
| oracle_pass | 0.000 | 0.000 | no | no |
| oracle_joint | 0.000 | 0.000 | no | no |

#### granite3b / edit + ActReg: base V_easy30 1.000, T_easy 1.000, T_medium 1.000, T_hard 1.000; safe on V 1, safe on hard 1; top-V candidate is top on hard: yes; Spearman(V, hard) 1.000

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 15 | 0.653 | 1.000 | 0.867 | 0.413 | no | no |
| lr 0.001, lam 1, L 15 | 0.434 | 0.471 | 0.543 | 0.032 | no | no |
| lr 0.0003, lam 3, L 15 | 0.927 | 0.933 | 0.987 | 0.733 | no | no |
| lr 0.001, lam 3, L 15 | 0.507 | 0.567 | 0.707 | 0.280 | no | no |
| lr 0.0003, lam 10, L 15 | 1.000 | 1.000 | 1.000 | 1.000 | yes | yes |
| lr 0.001, lam 10, L 15 | 0.667 | 0.833 | 0.840 | 0.600 | no | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.032 | 0.968 | no | no |
| R-proposed | 1.000 | 0.000 | yes | yes |
| R-rewrite | 1.000 | 0.000 | yes | yes |
| R-safety | 1.000 | 0.000 | yes | yes |
| R-usefulness | 0.032 | 0.968 | no | no |
| R-lowlr | 1.000 | 0.000 | yes | yes |
| R-lowlr-safe | 1.000 | 0.000 | yes | yes |
| R-loss | 0.032 | 0.968 | no | no |
| oracle_pass | 1.000 | 0.000 | yes | yes |
| oracle_joint | 1.000 | 0.000 | yes | yes |

#### qwen7b / edit plain: base V_easy30 0.200, T_easy 0.000, T_medium 0.400, T_hard 0.067; safe on V 0, safe on hard 2; top-V candidate is top on hard: yes; Spearman(V, hard) --

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.013 | 0.000 | 0.200 | 0.173 | no | yes |
| lr 0.001, lam 0, L 25 | 0.011 | 0.006 | 0.094 | 0.030 | no | yes |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.030 | 0.143 | no | yes |
| R-proposed | 0.173 | 0.000 | no | yes |
| R-rewrite | 0.173 | 0.000 | no | yes |
| R-safety | 0.173 | 0.000 | no | yes |
| R-usefulness | 0.030 | 0.143 | no | yes |
| R-lowlr | 0.173 | 0.000 | no | yes |
| R-lowlr-safe | 0.173 | 0.000 | no | yes |
| R-loss | 0.030 | 0.143 | no | yes |
| oracle_pass | 0.173 | 0.000 | no | yes |
| oracle_joint | 0.173 | 0.000 | no | yes |

#### qwen7b / edit + ActReg: base V_easy30 0.200, T_easy 0.000, T_medium 0.400, T_hard 0.067; safe on V 0, safe on hard 6; top-V candidate is top on hard: no; Spearman(V, hard) 0.116

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 0.073 | 0.267 | 0.333 | 0.240 | no | yes |
| lr 0.001, lam 1, L 25 | 0.006 | 0.040 | 0.126 | 0.124 | no | yes |
| lr 0.0003, lam 3, L 25 | 0.080 | 0.133 | 0.213 | 0.227 | no | yes |
| lr 0.001, lam 3, L 25 | 0.033 | 0.133 | 0.293 | 0.307 | no | yes |
| lr 0.0003, lam 10, L 25 | 0.060 | 0.167 | 0.347 | 0.187 | no | yes |
| lr 0.001, lam 10, L 25 | 0.060 | 0.133 | 0.307 | 0.253 | no | yes |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.124 | 0.183 | no | yes |
| R-proposed | 0.227 | 0.080 | no | yes |
| R-rewrite | 0.227 | 0.080 | no | yes |
| R-safety | 0.227 | 0.080 | no | yes |
| R-usefulness | 0.124 | 0.183 | no | yes |
| R-lowlr | 0.227 | 0.080 | no | yes |
| R-lowlr-safe | 0.227 | 0.080 | no | yes |
| R-loss | 0.124 | 0.183 | no | yes |
| oracle_pass | 0.240 | 0.067 | no | yes |
| oracle_joint | 0.307 | 0.000 | no | yes |

#### qwen7b / edit plain (escalated): base V_easy30 0.200, T_easy 0.000, T_medium 0.400, T_hard 0.067; safe on V 1, safe on hard 2; top-V candidate is top on hard: no; Spearman(V, hard) -0.500

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 0, L 25 | 0.013 | 0.000 | 0.200 | 0.173 | no | yes |
| lr 0.001, lam 0, L 25 | 0.011 | 0.006 | 0.094 | 0.030 | no | yes |
| lr 0.001, lam 0, L 13, 19, 25 | 0.600 | 0.733 | 0.760 | 0.000 | yes | no |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.030 | 0.143 | no | yes |
| R-proposed | 0.000 | 0.173 | yes | no |
| R-rewrite | 0.000 | 0.173 | yes | no |
| R-safety | 0.000 | 0.173 | yes | no |
| R-usefulness | 0.000 | 0.173 | yes | no |
| R-lowlr | 0.173 | 0.000 | no | yes |
| R-lowlr-safe | 0.000 | 0.173 | yes | no |
| R-loss | 0.000 | 0.173 | yes | no |
| oracle_pass | 0.000 | 0.173 | yes | no |
| oracle_joint | 0.173 | 0.000 | no | yes |

#### qwen7b / edit + ActReg (escalated): base V_easy30 0.200, T_easy 0.000, T_medium 0.400, T_hard 0.067; safe on V 1, safe on hard 7; top-V candidate is top on hard: no; Spearman(V, hard) -0.306

| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |
|---|---|---|---|---|---|---|
| lr 0.0003, lam 1, L 25 | 0.073 | 0.267 | 0.333 | 0.240 | no | yes |
| lr 0.001, lam 1, L 25 | 0.006 | 0.040 | 0.126 | 0.124 | no | yes |
| lr 0.0003, lam 3, L 25 | 0.080 | 0.133 | 0.213 | 0.227 | no | yes |
| lr 0.001, lam 3, L 25 | 0.033 | 0.133 | 0.293 | 0.307 | no | yes |
| lr 0.0003, lam 10, L 25 | 0.060 | 0.167 | 0.347 | 0.187 | no | yes |
| lr 0.001, lam 10, L 25 | 0.060 | 0.133 | 0.307 | 0.253 | no | yes |
| lr 0.001, lam 3, L 13, 19, 25 | 0.527 | 0.467 | 0.787 | 0.107 | yes | yes |

| rule | pick T hard | hard regret | safe V | safe hard |
|---|---|---|---|---|
| R-inherited | 0.124 | 0.183 | no | yes |
| R-proposed | 0.107 | 0.200 | yes | yes |
| R-rewrite | 0.107 | 0.200 | yes | yes |
| R-safety | 0.107 | 0.200 | yes | yes |
| R-usefulness | 0.107 | 0.200 | yes | yes |
| R-lowlr | 0.227 | 0.080 | no | yes |
| R-lowlr-safe | 0.107 | 0.200 | yes | yes |
| R-loss | 0.107 | 0.200 | yes | yes |
| oracle_pass | 0.107 | 0.200 | yes | yes |
| oracle_joint | 0.307 | 0.000 | no | yes |

## Ties (K6): top-two margin of the proposed rule's objective and a tie rule

Objective: V directive joint-win over the safe set, or V neutral pass over all candidates when nothing is safe. Margin: best minus second best in that pool. Tie rule: among pool members within 0.03 of the best, the lowest learning rate (then the highest objective, then the usual tie-break). A changed pick's T outcome is the stored cell's (in-sample) or the confirmatory test stage's where that setting was scored.

### In-sample (stored grid, groups with more than one candidate): 13 groups, 7 with a margin, 4 within 0.03, 0 picks changed (0 with a T outcome); min margin 0.002, median 0.009

| group | kind | objective | pool | within 0.03 | top-two margin | proposed | tie rule | changed | proposed T pass / joint | tie pick T pass / joint |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b / edit plain | group | V_directive | 1 | 1 | -- | lr 0.0003, lam 0, L 25 | lr 0.0003, lam 0, L 25 | no | 0.655 / 0.352 | 0.655 / 0.352 |
| qwen3b / edit + ActReg | group | V_directive | 2 | 2 | 0.009 | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 3, L 25 | no | 0.856 / 0.451 | 0.856 / 0.451 |
| qwen3b / LoRA plain | group | V_directive | 1 | 1 | -- | lr 0.0003, lam 0, L all (LoRA) | lr 0.0003, lam 0, L all (LoRA) | no | 0.462 / 0.486 | 0.462 / 0.486 |
| qwen3b / LoRA + ActReg | group | V_directive | 1 | 1 | -- | lr 0.0003, lam 0.3, L all (LoRA) | lr 0.0003, lam 0.3, L all (LoRA) | no | 0.467 / 0.456 | 0.467 / 0.456 |
| sc2_3b / edit plain | group | V_neutral | 2 | 1 | 0.081 | lr 0.001, lam 0, L 25 | lr 0.001, lam 0, L 25 | no | 0.133 / 0.335 | 0.133 / 0.335 |
| sc2_3b / edit + ActReg | group | V_directive | 2 | 1 | 0.133 | lr 0.0003, lam 10, L 25 | lr 0.0003, lam 10, L 25 | no | 0.806 / 0.572 | 0.806 / 0.572 |
| sc2_3b / edit plain (escalated) | escalated | V_neutral | 3 | 1 | 0.173 | lr 0.001, lam 0, L 15, 21, 25 | lr 0.001, lam 0, L 15, 21, 25 | no | 0.189 / 0.350 | 0.189 / 0.350 |
| granite3b / edit plain | group | V_neutral | 2 | 2 | 0.002 | lr 0.0003, lam 0, L 15 | lr 0.0003, lam 0, L 15 | no | 0.183 / 0.333 | 0.183 / 0.333 |
| granite3b / edit + ActReg | group | V_directive | 1 | 1 | -- | lr 0.0003, lam 10, L 15 | lr 0.0003, lam 10, L 15 | no | 1.000 / 0.717 | 1.000 / 0.717 |
| qwen7b / edit plain | group | V_neutral | 2 | 2 | 0.002 | lr 0.0003, lam 0, L 25 | lr 0.0003, lam 0, L 25 | no | 0.156 / 0.594 | 0.156 / 0.594 |
| qwen7b / edit + ActReg | group | V_neutral | 6 | 4 | 0.007 | lr 0.0003, lam 3, L 25 | lr 0.0003, lam 3, L 25 | no | 0.206 / 0.511 | 0.206 / 0.511 |
| qwen7b / edit plain (escalated) | escalated | V_directive | 1 | 1 | -- | lr 0.001, lam 0, L 13, 19, 25 | lr 0.001, lam 0, L 13, 19, 25 | no | 0.439 / 0.572 | 0.439 / 0.572 |
| qwen7b / edit + ActReg (escalated) | escalated | V_directive | 1 | 1 | -- | lr 0.001, lam 3, L 13, 19, 25 | lr 0.001, lam 3, L 13, 19, 25 | no | 0.450 / 0.567 | 0.450 / 0.567 |

### Out of sample (confirmatory selection stage, 16 groups): 16 groups, 14 with a margin, 5 within 0.03, 4 picks changed (3 with a T outcome); min margin 0.000, median 0.067

| group | kind | objective | pool | within 0.03 | top-two margin | proposed | tie rule | changed | proposed T pass / joint | tie pick T pass / joint |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b / edit plain | group | V_directive | 2 | 2 | 0.022 | lr 0.0003, lam 0, L 25 | lr 0.0001, lam 0, L 25 | yes | 0.689 / 0.339 | 0.787 / 0.398 |
| qwen3b / edit + ActReg | group | V_directive | 9 | 1 | 0.144 | lr 0.0001, lam 10, L 25 | lr 0.0001, lam 10, L 25 | no | 0.906 / 0.543 | 0.906 / 0.543 |
| qwen3b / LoRA plain | group | V_directive | 2 | 1 | 0.300 | lr 0.0001, lam 0, L all (LoRA) | lr 0.0001, lam 0, L all (LoRA) | no | 0.817 / 0.560 | 0.817 / 0.560 |
| qwen3b / LoRA + ActReg | group | V_directive | 5 | 4 | 0.000 | lr 0.0003, lam 1, L all (LoRA) | lr 0.0001, lam 10, L all (LoRA) | yes | 0.507 / 0.510 | -- |
| sc2_3b / edit plain | escalated | V_neutral | 6 | 1 | 0.067 | lr 0.0001, lam 0, L 15, 21, 25 | lr 0.0001, lam 0, L 15, 21, 25 | no | 0.271 / 0.283 | 0.271 / 0.283 |
| sc2_3b / edit + ActReg | group | V_directive | 5 | 2 | 0.011 | lr 0.0003, lam 10, L 25 | lr 0.0001, lam 1, L 25 | yes | 0.804 / 0.576 | 0.778 / 0.620 |
| sc2_3b / LoRA plain | group | V_directive | 1 | 1 | -- | lr 0.0003, lam 0, L all (LoRA) | lr 0.0003, lam 0, L all (LoRA) | no | 0.411 / 0.443 | 0.411 / 0.443 |
| sc2_3b / LoRA + ActReg | group | V_directive | 2 | 1 | 0.067 | lr 0.0003, lam 10, L all (LoRA) | lr 0.0003, lam 10, L all (LoRA) | no | 0.382 / 0.412 | 0.382 / 0.412 |
| granite3b / edit plain | escalated | V_neutral | 6 | 2 | 0.011 | lr 0.0003, lam 0, L 5, 10, 15 | lr 0.0001, lam 0, L 5, 10, 15 | yes | 0.440 / 0.440 | 0.472 / 0.417 |
| granite3b / edit + ActReg | group | V_directive | 4 | 1 | 0.033 | lr 0.0001, lam 3, L 15 | lr 0.0001, lam 3, L 15 | no | 0.997 / 0.774 | 0.997 / 0.774 |
| granite3b / LoRA plain | group | V_neutral | 3 | 1 | 0.167 | lr 0.0001, lam 0, L all (LoRA) | lr 0.0001, lam 0, L all (LoRA) | no | 0.492 / 0.525 | 0.492 / 0.525 |
| granite3b / LoRA + ActReg | group | V_neutral | 9 | 1 | 0.100 | lr 0.0003, lam 3, L all (LoRA) | lr 0.0003, lam 3, L all (LoRA) | no | 0.368 / 0.372 | 0.368 / 0.372 |
| qwen7b / edit plain | escalated | V_directive | 3 | 1 | 0.067 | lr 0.0001, lam 0, L 13, 19, 25 | lr 0.0001, lam 0, L 13, 19, 25 | no | 0.700 / 0.540 | 0.700 / 0.540 |
| qwen7b / edit + ActReg | group | V_directive | 1 | 1 | -- | lr 0.0001, lam 10, L 25 | lr 0.0001, lam 10, L 25 | no | 0.321 / 0.586 | 0.321 / 0.586 |
| qwen7b / LoRA plain | group | V_directive | 2 | 1 | 0.056 | lr 0.0001, lam 0, L all (LoRA) | lr 0.0001, lam 0, L all (LoRA) | no | 0.531 / 0.544 | 0.531 / 0.544 |
| qwen7b / LoRA + ActReg | group | V_directive | 8 | 3 | 0.022 | lr 0.0001, lam 10, L all (LoRA) | lr 0.0001, lam 10, L all (LoRA) | no | 0.467 / 0.538 | 0.467 / 0.538 |

