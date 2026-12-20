# Rule sensitivity (configuration paper, RQ1)

Command: `python harness/analysis/rule_sensitivity.py` (run from `<root>\actreg_rr`)

Inputs (read-only): cells `<root>/actreg_rr/runs/<model>/cells/bench__*.json` and `<root>/actreg_rr_locus/runs_next/<model>/cells/nxbench__*.json`; reference `<root>\actreg_rr\harness\analysis\select_config.json`.
Loaded 64 settings, 1194 training runs, 1914 cells (+8 base cells); per model: {"qwen3b": 1234, "sc2_3b": 240, "granite3b": 200, "qwen7b": 240}.
Paper configuration: DELTA 0.05, |V| 30, objective directive joint-win. Subsets: sizes [10, 15, 20, 25], 50 resamples each, numpy default_rng seed 20261018, the same subsets for every model; the base model's safety reference is recomputed on the subset. Safety comparison uses a 1e-09 tolerance (relevant only at DELTA 0).
Cross-check against select_config.json: all picks match.

## DELTA (full V, joint-win objective)
Cell: selected (lam, lr), same as paper?, T neutral pass / T directive joint-win.

| model | DELTA | edit plain | edit + ActReg | LoRA plain | LoRA + ActReg | 3 edits plain | 3 edits + ActReg |
|---|---|---|---|---|---|---|---|
| qwen3b | 0 | lam0 lr0.0003 same 0.66/0.35 | lam3 lr0.0003 same 0.86/0.45 | lam0 lr0.0003 same 0.46/0.49 | lam0.3 lr0.0003 same 0.47/0.46 | lam0 lr0.001 same 0.43/0.49 | lam3 lr0.001 same 0.36/0.36 |
| qwen3b | 0.025 | lam0 lr0.0003 same 0.66/0.35 | lam3 lr0.0003 same 0.86/0.45 | lam0 lr0.0003 same 0.46/0.49 | lam0.3 lr0.0003 same 0.47/0.46 | lam0 lr0.001 same 0.43/0.49 | lam3 lr0.001 same 0.36/0.36 |
| qwen3b | 0.05 | lam0 lr0.0003 same 0.66/0.35 | lam3 lr0.0003 same 0.86/0.45 | lam0 lr0.0003 same 0.46/0.49 | lam0.3 lr0.0003 same 0.47/0.46 | lam0 lr0.001 same 0.43/0.49 | lam3 lr0.001 same 0.36/0.36 |
| qwen3b | 0.1 | lam0 lr0.0003 same 0.66/0.35 | lam3 lr0.0003 same 0.86/0.45 | lam0 lr0.0003 same 0.46/0.49 | lam0.3 lr0.0003 same 0.47/0.46 | lam0 lr0.001 same 0.43/0.49 | lam3 lr0.001 same 0.36/0.36 |
| sc2_3b | 0 | lam0 lr0.001 same 0.13/0.34 | lam10 lr0.0003 same 0.81/0.57 | -- | -- | lam0 lr0.001 same 0.19/0.35 | lam3 lr0.001 same 0.27/0.42 |
| sc2_3b | 0.025 | lam0 lr0.001 same 0.13/0.34 | lam10 lr0.0003 same 0.81/0.57 | -- | -- | lam0 lr0.001 same 0.19/0.35 | lam3 lr0.001 same 0.27/0.42 |
| sc2_3b | 0.05 | lam0 lr0.001 same 0.13/0.34 | lam10 lr0.0003 same 0.81/0.57 | -- | -- | lam0 lr0.001 same 0.19/0.35 | lam3 lr0.001 same 0.27/0.42 |
| sc2_3b | 0.1 | lam0 lr0.001 same 0.13/0.34 | lam10 lr0.0003 same 0.81/0.57 | -- | -- | lam0 lr0.001 same 0.19/0.35 | lam3 lr0.001 same 0.27/0.42 |
| granite3b | 0 | lam0 lr0.0003 same 0.18/0.33 | lam10 lr0.0003 same 1.00/0.72 | -- | -- | -- | -- |
| granite3b | 0.025 | lam0 lr0.0003 same 0.18/0.33 | lam10 lr0.0003 same 1.00/0.72 | -- | -- | -- | -- |
| granite3b | 0.05 | lam0 lr0.0003 same 0.18/0.33 | lam10 lr0.0003 same 1.00/0.72 | -- | -- | -- | -- |
| granite3b | 0.1 | lam0 lr0.0003 same 0.18/0.33 | lam10 lr0.0003 same 1.00/0.72 | -- | -- | -- | -- |
| qwen7b | 0 | lam0 lr0.0003 same 0.16/0.59 | lam3 lr0.0003 same 0.21/0.51 | -- | -- | lam0 lr0.001 same 0.44/0.57 | lam3 lr0.001 same 0.45/0.57 |
| qwen7b | 0.025 | lam0 lr0.0003 same 0.16/0.59 | lam3 lr0.0003 same 0.21/0.51 | -- | -- | lam0 lr0.001 same 0.44/0.57 | lam3 lr0.001 same 0.45/0.57 |
| qwen7b | 0.05 | lam0 lr0.0003 same 0.16/0.59 | lam3 lr0.0003 same 0.21/0.51 | -- | -- | lam0 lr0.001 same 0.44/0.57 | lam3 lr0.001 same 0.45/0.57 |
| qwen7b | 0.1 | lam0 lr0.0003 same 0.16/0.59 | lam3 lr0.0003 same 0.21/0.51 | -- | -- | lam0 lr0.001 same 0.44/0.57 | lam3 lr0.001 same 0.45/0.57 |

## Objective (full V, DELTA 0.05)

| model | objective | edit plain | edit + ActReg | LoRA plain | LoRA + ActReg | 3 edits plain | 3 edits + ActReg |
|---|---|---|---|---|---|---|---|
| qwen3b | joint | lam0 lr0.0003 same 0.66/0.35 | lam3 lr0.0003 same 0.86/0.45 | lam0 lr0.0003 same 0.46/0.49 | lam0.3 lr0.0003 same 0.47/0.46 | lam0 lr0.001 same 0.43/0.49 | lam3 lr0.001 same 0.36/0.36 |
| qwen3b | pass | lam0 lr0.0003 same 0.66/0.35 | lam3 lr0.0003 same 0.86/0.45 | lam0 lr0.0003 same 0.46/0.49 | lam0.3 lr0.0003 same 0.47/0.46 | lam0 lr0.001 same 0.43/0.49 | lam3 lr0.001 same 0.36/0.36 |
| sc2_3b | joint | lam0 lr0.001 same 0.13/0.34 | lam10 lr0.0003 same 0.81/0.57 | -- | -- | lam0 lr0.001 same 0.19/0.35 | lam3 lr0.001 same 0.27/0.42 |
| sc2_3b | pass | lam0 lr0.001 same 0.13/0.34 | lam10 lr0.0003 same 0.81/0.57 | -- | -- | lam0 lr0.001 same 0.19/0.35 | lam3 lr0.001 same 0.27/0.42 |
| granite3b | joint | lam0 lr0.0003 same 0.18/0.33 | lam10 lr0.0003 same 1.00/0.72 | -- | -- | -- | -- |
| granite3b | pass | lam0 lr0.0003 same 0.18/0.33 | lam10 lr0.0003 same 1.00/0.72 | -- | -- | -- | -- |
| qwen7b | joint | lam0 lr0.0003 same 0.16/0.59 | lam3 lr0.0003 same 0.21/0.51 | -- | -- | lam0 lr0.001 same 0.44/0.57 | lam3 lr0.001 same 0.45/0.57 |
| qwen7b | pass | lam0 lr0.0003 same 0.16/0.59 | lam3 lr0.0003 same 0.21/0.51 | -- | -- | lam0 lr0.001 same 0.44/0.57 | lam3 lr0.001 same 0.45/0.57 |

## Size of V (DELTA 0.05, joint-win objective)
Cell: share of resamples selecting the paper's setting; median [p10, p90] of the selection's T neutral pass.

| model | |V| | edit plain | edit + ActReg | LoRA plain | LoRA + ActReg | 3 edits plain | 3 edits + ActReg |
|---|---|---|---|---|---|---|---|
| qwen3b | 10 | 0.96; 0.66 [0.66, 0.66] | 0.52; 0.86 [0.73, 0.86] | 1.00; 0.46 [0.46, 0.46] | 1.00; 0.47 [0.47, 0.47] | 1.00; 0.43 [0.43, 0.43] | 1.00; 0.36 [0.36, 0.36] |
| qwen3b | 15 | 0.94; 0.66 [0.66, 0.66] | 0.56; 0.86 [0.73, 0.86] | 1.00; 0.46 [0.46, 0.46] | 1.00; 0.47 [0.47, 0.47] | 1.00; 0.43 [0.43, 0.43] | 1.00; 0.36 [0.36, 0.36] |
| qwen3b | 20 | 1.00; 0.66 [0.66, 0.66] | 0.46; 0.73 [0.73, 0.86] | 1.00; 0.46 [0.46, 0.46] | 1.00; 0.47 [0.47, 0.47] | 1.00; 0.43 [0.43, 0.43] | 1.00; 0.36 [0.36, 0.36] |
| qwen3b | 25 | 1.00; 0.66 [0.66, 0.66] | 0.64; 0.86 [0.73, 0.86] | 1.00; 0.46 [0.46, 0.46] | 1.00; 0.47 [0.47, 0.47] | 1.00; 0.43 [0.43, 0.43] | 1.00; 0.36 [0.36, 0.36] |
| sc2_3b | 10 | 0.84; 0.13 [0.13, 0.39] | 0.74; 0.81 [0.77, 0.81] | -- | -- | 1.00; 0.19 [0.19, 0.19] | 1.00; 0.27 [0.27, 0.27] |
| sc2_3b | 15 | 0.98; 0.13 [0.13, 0.13] | 0.94; 0.81 [0.81, 0.81] | -- | -- | 1.00; 0.19 [0.19, 0.19] | 1.00; 0.27 [0.27, 0.27] |
| sc2_3b | 20 | 1.00; 0.13 [0.13, 0.13] | 0.98; 0.81 [0.81, 0.81] | -- | -- | 1.00; 0.19 [0.19, 0.19] | 1.00; 0.27 [0.27, 0.27] |
| sc2_3b | 25 | 1.00; 0.13 [0.13, 0.13] | 1.00; 0.81 [0.81, 0.81] | -- | -- | 1.00; 0.19 [0.19, 0.19] | 1.00; 0.27 [0.27, 0.27] |
| granite3b | 10 | 0.56; 0.18 [0.18, 0.22] | 0.98; 1.00 [1.00, 1.00] | -- | -- | -- | -- |
| granite3b | 15 | 0.62; 0.18 [0.18, 0.22] | 0.98; 1.00 [1.00, 1.00] | -- | -- | -- | -- |
| granite3b | 20 | 0.48; 0.22 [0.18, 0.22] | 1.00; 1.00 [1.00, 1.00] | -- | -- | -- | -- |
| granite3b | 25 | 0.58; 0.18 [0.18, 0.22] | 0.98; 1.00 [1.00, 1.00] | -- | -- | -- | -- |
| qwen7b | 10 | 0.76; 0.16 [0.05, 0.16] | 0.22; 0.25 [0.21, 0.28] | -- | -- | 1.00; 0.44 [0.44, 0.44] | 1.00; 0.45 [0.45, 0.45] |
| qwen7b | 15 | 0.68; 0.16 [0.05, 0.16] | 0.20; 0.26 [0.21, 0.28] | -- | -- | 1.00; 0.44 [0.44, 0.44] | 1.00; 0.45 [0.45, 0.45] |
| qwen7b | 20 | 0.72; 0.16 [0.05, 0.16] | 0.34; 0.26 [0.21, 0.28] | -- | -- | 1.00; 0.44 [0.44, 0.44] | 1.00; 0.45 [0.45, 0.45] |
| qwen7b | 25 | 0.84; 0.16 [0.05, 0.16] | 0.56; 0.21 [0.21, 0.28] | -- | -- | 1.00; 0.44 [0.44, 0.44] | 1.00; 0.45 [0.45, 0.45] |

Outputs: `<root>\actreg_rr\harness\analysis\rule_sensitivity.json`, `<root>\actreg_rr\harness\analysis\rule_sensitivity.md`, `<root>\actreg_rr\paper\manuscript\sections\gen\rule_sensitivity.tex`.
