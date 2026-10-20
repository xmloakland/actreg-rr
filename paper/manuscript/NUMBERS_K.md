# NUMBERS_K.md: sources of the numbers in the text of Paper K

Revised 2026-10-18 after the verifier's pass and the length revision; 2026-10-19 after
the second verifier pass (RQ4 safe-setting facts, sham contrasts by outcome). Every number in
the prose, the captions and the inline tables is listed with the results file it was
read from. Generated table bodies (`sections/gen/*.tex`) are written by the analysis
scripts named in their headers and are not repeated here.

Abbreviations (paths relative to `D:\actreg_rr` unless given):
- `RESULTS.json` = `runs/RESULTS.json`; `RESULTS.md` = `runs/RESULTS.md` (main study,
  pre-specified; hypothesis table, main-study table, development-split table, LoRA
  collapse check).
- `NEXT.md` = `D:\actreg_rr_locus\runs_next\NEXT_RESULTS.md` (follow-up experiments:
  cell list, D-block learning-rate swap, L-block layer experiment, E2 per-model grid,
  E3d/E3m depth and three-edit blocks, contrast table).
- `select.json` = `harness/analysis/select_config.json` (validation/test analysis of the
  stored runs: per model/approach picks, n_safe/n_settings, V_pass/V_directive,
  T_pass/T_directive and contrasts).
- `CONFIRM.json` = `runs_confirm/CONFIRM_RESULTS.json` (replication: design, selection,
  test cells, primary tests, secondary and supplementary contrasts, layer check);
  `CONFIRM.md` = `runs_confirm/CONFIRM_RESULTS.md` (run counts, deviations);
  `ledger` = `runs_confirm/ledger.jsonl`.
- `CONFIRM2.json` = `runs_confirm2/CONFIRM2_RESULTS.json`; `DESIGN2` =
  `runs_confirm2/DESIGN2.json`.
- `eff.md` = `harness/analysis/effectiveness.md` (+ `effectiveness.json`);
  `sens.md` = `harness/analysis/rule_sensitivity.md`; `cost.md` =
  `harness/analysis/cost.md`.
- `profile` = `D:\actreg3\runs\profile.md`; `RESULTS3` = `D:\actreg3\RESULTS.md`
  (companion paper, working results; sections 2 and 6).
- `design.json` = `harness/frozen/design.json` (main study: seeds, grids, taus, gate
  rates, prompts, decoding budget); `confirm.py` = `harness/actreg2/confirm.py`
  (replication design constants); `config.py` = `harness/actreg2/config.py` (models,
  revisions, repetition penalties); `bench` = the 66-task benchmark file in
  `harness/assets` (task ids, provenance, difficulty labels, validity self-check).
- `paper 1` = \citep{actreg}, the earlier study's manuscript and replication archive
  (its numbers are quoted as published; the probes' `youden_tau` is also in
  `profile`).

## Abstract and introduction (01)

| number | source |
|---|---|
| 0.65 vs 0.53 (directive joint-win, earlier study); 0.73, 0.77, 0.23 (neutral pass); 30 tasks | paper 1 (results tables) |
| 60 runs per condition; 66 tasks | design.json seeds 100--159; bench (66 tasks) |
| 0.40, 0.59, 26 of 60, 0.74, one run collapsed | RESULTS.md main-study table (plain 0.40 / 26 collapsed; ActReg 0.74 / 1 collapsed; base 0.59) |
| +0.35 [0.27, 0.42], 57 of 60, "seven times the runs" (60 vs 8) | RESULTS.json `checks.1_positive_control` (mean 0.3480, ci95 [0.2749, 0.4211], n_pos 57, n 60); paper 1 (8 runs) |
| within 0.03 (plain LoRA 0.56 vs base 0.59) | RESULTS.md LoRA collapse check |
| +0.02 to +0.09 (inherited rule, three other models) | RESULTS.json secondary block, actreg minus plain per model (+0.08, +0.09, +0.02) |
| 30 validation tasks; 0.01 (two safe candidates) | select.json N_VAL 30; qwen3b edit actreg V_directive 0.69 vs 0.68 |
| 20% to 56%; 48% to 62% (fallback shares); 46% to 64% | sens.md Size-of-V table: qwen7b edit_actreg 0.22/0.20/0.34/0.56; granite3b edit_plain 0.56/0.62/0.48/0.58; qwen3b edit_actreg 0.52/0.56/0.46/0.64 |
| 5.8 to 10.7 GPU-hours | cost.md selection h: 6.36, 5.84, 10.72, 9.75 |
| 20 new runs; +0.22 to +0.56; +0.09 to +0.51; six tests; eight tests | CONFIRM.json primary tests (gen/confirm_primary rows (a)/(b), three 3B models); design seeds 500--519 |
| +0.29, +0.16 (round 2) | CONFIRM2.json primary tests (gen/confirm2_contrasts rows (a), (b)) |
| +0.21 (Qwen-3B, over runs and over tasks) | eff.md qwen3b edit_actreg +0.210 [+0.192, +0.228] runs; +0.210 [+0.008, +0.412] tasks |
| 89%, 97% (unchanged shares) | eff.md same_neutral sc2_3b 0.890, granite3b 0.969 |
| +0.08 (Granite, over runs; tasks interval includes zero); −0.01 (StarCoder2); −0.05 (Qwen-7B, three edits, round 2) | eff.md granite3b edit_actreg +0.079 [+0.069, +0.089] runs, [−0.039, +0.197] tasks; sc2_3b edit_actreg −0.007; qwen7b@2 edit_actreg −0.046 |

## Background (02)

| number | source |
|---|---|
| 170 pairs; AUCs 0.976, 0.997, 1.000, 0.996; 30 tasks; 8 runs; 0.65, 0.53, 0.68, 0.73, 0.23, 0.47, 0.77; 0.47 vs 0.22 (StarCoder2), 0.29 vs 0.29 (Granite), 0.20 (Qwen-7B base); three runs | paper 1 (probe table, results tables, cross-model table) |
| r = 8; 2rd ≈ 3.3×10^4; d = 2048; κ = 10 | design.json / harness (rank 8; hidden size 2048 from config.py / profile `d_model`) |
| gate rate 0.19; Youden's index 2.73 | design.json `taus` and gate rates; profile `youden_tau` 2.731 |
| 0.57 vs 0.77 (base neutral pass on the 30 shared tasks, reworded vs original prompt) | select.json qwen3b base V_pass 0.567 (profile `base_val_pass` 0.5667); paper 1 (0.77) |
| 36 new tasks | bench |

## Setting (03)

| number | source |
|---|---|
| tab:models: layers 36/30/32/28, probe layers 25/25/15/25, depth 72/87/50/93%, base neutral pass 0.59/0.76/1.00/0.20, directive pass 0.44/0.74/0.59/0.61, directive joint-win 0.44/0.62/0.56/0.59; 65 of 66 unchanged (Granite) | profile `n_layers`, `l_star`, `base_neutral_pass_main`, `base_directive_joint_main`; runs/<model>/cells/bench__base__{neutral,directive}.json (directive pass; Granite unchanged count from the base cell's `diff_sim`/`same` records) |
| 90 pairs; 57 two-cluster, 33 three-cluster; 24 development pairs | training corpus and development split files in `harness/assets` (counts as in RESULTS.md design section) |
| 66 tasks; 30 inherited, 36 new; 21 August 2026; 6 easy, 15 medium, 15 hard; first 30 easy | bench (provenance, authoring date, difficulty labels) |
| 0.61 vs 0.57, 0.78 vs 0.73, 1.00 vs 1.00, 0.19 vs 0.20 (base, T vs V) | select.json base T_pass / V_pass per model |
| 448 new tokens; repetition penalty 1.05 (Qwen-3B), 1.1 (Qwen-7B) | design.json decoding budget; config.py generation parameters |
| 0.30 (collapse threshold) | confirm.py / select_config.py COLLAPSE |
| parameters 3.3×10^4, 9.8×10^4, ≈1.5×10^7; rank 8, α = 16 | harness parameter counts (edit: 2rd; three edits: 3×2rd; LoRA: peft `trainable parameters` as recorded in RESULTS.md design section) |
| 200 steps; batch size one; gate rate 0.19 and 0.93 | design.json |
| 60 runs, seeds 100--159; λ = 3, lr = 1e-3; LoRA λ = 0.3, lr = 3e-4; grid λ ∈ {0.3, 1, 3, 10}, lr ∈ {1e-4, 3e-4, 1e-3}; five settings tied; 24 runs, seeds 100--123; five hypotheses, four checks; commit 75536cb; 0.15; 0.56 vs 0.59; seeds 50--55 | design.json; RESULTS.md (design and hypothesis table, LoRA collapse check, development-split table for the tie) |
| follow-up blocks: seeds 200--211, 300--304; 12, 6, 5 runs; layers 5, 15, 25, 35; λ ∈ {0, 1, 3, 10}; lr ∈ {3e-4, 1e-3}; 72% depth | NEXT.md cell list (REF1/L1/L2 12 and 6 runs; E2.* 5 runs; E3d/E3m 5 runs) |
| δ = 0.05 | select_config.py DELTA; confirm.py |
| 267.6 GPU-hours; tab:compute body | cost.md "Grand total GPU hours over the four ledgers: 267.63"; gen/cost |
| PyTorch 2.6.0, transformers 5.5.4, peft 0.19.1; RTX 3090, 24 GB | run ledgers' environment records (cost.md GPU line; paper 1 stack) |

## RQ1 (04)

| number | source |
|---|---|
| tab:transfer (base, λ, plain, collapsed, ActReg, protection, ActReg − sham, per model) | RESULTS.json main-study and secondary blocks (paired contrasts with ci95); RESULTS.md main-study table (collapsed counts 26/60, 23/24, 12/24, 24/24) |
| 0.88 (λ = 0.3), 0.23, zero at every λ, 0.29 (λ = 10) | RESULTS.md development-split table (runs/<model>/dev cells) and the StarCoder2 λ = 0.3 bench cell |
| plain LoRA 0.21, 9 of 12; 0.56, 7 of 60, 0.61; −0.35 [−0.51, −0.19]; plain edit 0.64, 1 of 12; 0.38, 7 of 12; +0.26 [0.04, 0.47]; ActReg 0.82, 0 collapsed; +0.19 [0.06, 0.31]; 0.56 vs 0.48, +0.08 [0.05, 0.12]; 0.74, 1 of 60; −0.06 [−0.25, 0.13]; −0.03 [−0.27, 0.20] | RESULTS.md main-study table (60-run rows); NEXT.md D-block cells and contrast table (12-run rows) |
| tab:grid (all cells) | NEXT.md E2 cells (neutral pass / directive joint-win / collapsed per cell) |
| 0.26, 0.09, 0.25; 0.82 vs 0.26, +0.56 [0.48, 0.65]; 0.25 → 0.90, +0.64 [0.52, 0.76]; 1.00; 0.02 (neutral joint-win) | NEXT.md E2 cells and contrasts |
| layer experiment: +0.18 [0.04, 0.31], −0.09 [−0.25, 0.08], −0.32 [−0.55, −0.09]; 0.68, 0.62, 0.57, 0.51; 0.61 | NEXT.md L-block contrasts and cells. The layer-25 plain value 0.57 was recomputed on 2026-10-18 as the mean of `summary.pass` over `D:\actreg_rr_locus\runs_next\qwen3b\cells\nxbench__nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s20[0-5]__neutral.json` (0.7576, 0.8182, 0.1667, 0.7576, 0.4091, 0.5152; mean 0.5707) |
| three edits: 0.02 → 0.51, +0.49 [0.18, 0.81]; 0.72 vs 0.59; 0.48, −0.03 [−0.21, 0.16]; layers 13, 19, 25; 0.37 vs 0.75 (15, 20, 25); 0.36 vs 0.55 (15, 21, 25) | NEXT.md E3m rows and contrast table (E3m.qwen7b.T 0.512, E3m.qwen7b.P3 0.485, E3m.qwen3b.P3 0.370, E3m.sc2_3b.P3 0.361; references E3r/E2 0.752, 0.545) |
| tab:select (p0 0.57/0.73/1.00/0.20; selections; safe/tried 2/2, 2/7, 1/6, 0/6, 1/1; 0.69 vs 0.68); 5 to 83 runs | select.json picks, n_safe/n_settings, base V_pass, V_directive, n_runs |
| 64 settings, 1,194 runs; 50 subsets; sizes 10, 15, 20, 25; δ ∈ {0, 0.025, 0.05, 0.1}; 74% to 100%; 0.81, 1.00; 46% to 64%; 0.73 vs 0.86; 0.61; 20% to 56%; 48% to 62%; 0.18, 0.22 | sens.md header and tables (gen/rule_sensitivity) |
| 24 settings × 3 seeds; 3 plain + 9 ActReg three-edit settings; 6.4, 5.8, 10.7, 9.7; 8 plain, 24 ActReg, 2 LoRA; 6.8; 13.0 of 86.6; 73.5 | ledger (nx_train keys with three-layer loci, seeds 400--402); cost.md selection h and confirm row (train 13.02, eval 73.52, total 86.55); DESIGN2 |
| 0.46 vs 0.61; 0.41 vs 0.78 | select.json qwen3b LoRA plain T_pass vs base T_pass; gen/confirm_test StarCoder2 LoRA plain and base |

## RQ2 (05)

| number | source |
|---|---|
| tab:test (all rows, run counts 12, 66, 60, 77, 29, 5, 24) | select.json per model/approach T_pass, T_directive, n_runs |
| 0.86 vs 0.61, +0.25 [0.21, 0.28]; 0.81 vs 0.78; 1.00; 0.45 vs 0.19, +0.26 [0.12, 0.39]; 29 of 36, 36 of 36; +0.20 [0.08, 0.32]; +0.63 [0.52, 0.75]; +0.82 [0.75, 0.88]; 0.45 vs 0.44, +0.01 [−0.08, 0.10]; 0.69 vs 0.57; 0.46 vs 0.61, −0.15 [−0.19, −0.11]; 0.49 vs 0.45; +0.12 [0.08, 0.16]; +0.15 [0.12, 0.19]; −0.01, +0.02, −0.02 | select.json contrasts and per-task records of the selected settings |
| tab:confirm (grid, 24 settings, seeds 400--402, three-edit layers, seeds 500--519, 25/50/75%, Holm over eight, −0.05, 0.30, 85.5, 82.8) | confirm.py and CONFIRM.json `design`; cost.md confirm rows (82.8 = 13.33 + 12.46 + 36.66 + 24.10 less the added comparisons, as in CONFIRM.md) |
| 894 runs, 1,796 evaluations | CONFIRM.md run counts |
| selected settings: nine of nine; 0.95; 0.15; 0.89, 0.99; 0.20 | gen/confirm_select (CONFIRM.json selection) |
| 0.91, 0.80, 1.00 vs 0.61, 0.78, 1.00; +0.22, +0.53, +0.56; +0.09, +0.39, +0.51; 0.69, 0.82; 0.27, 16 of 20; 0.41, 4 of 20; 0.72; 0.44, 0.49; 0.70, 0.53, 0.32, 0.19; −0.38, −0.21 | gen/confirm_test, gen/confirm_primary, gen/confirm_select (CONFIRM.json) |
| 0.37 to 0.56; 0.19; +0.21, +0.08, −0.01, +0.08, +0.00; 0.14 to 0.32; 0.04 to 0.05; +0.23, +0.18; 0.78, 1.00; 0.66 vs 0.58; 0.60 vs 0.66; 0.31, 0.12, 0.06, −0.03; 0.59; +0.31, +0.22; 0.99 vs 1.00; 0.15; +0.13; +0.01, +0.01 | gen/confirm_secondary (CONFIRM.json secondary contrasts); runs_confirm/<model>/selection file (V_directive 0.60 vs 0.66) |
| 79%, 93%, 89%, 97% | eff.md same_neutral (edit_sham, edit_actreg) |
| layer check: 0.91, 0.43, 0.10; 0.74 to 0.83; 0.64 to 0.67; 1.00; 0.74 vs 0.57; 0.20, 0.62, 0.58, 0.92 | gen/confirm_layer (CONFIRM.json layer check) |
| 180 modules, 11.9M; two non-finite runs; 12 October 2026; 82.8, 85.5 | CONFIRM.md deviations; ledger `nx_nonfinite` lines; cost.md |
| 60 runs, 120 evaluations, 3.8 GPU-hours; 0.78 both, +0.00 [−0.01, +0.01]; 0.61 vs 0.66, +0.05 [+0.04, +0.07]; +0.03 [+0.01, +0.04]; +0.08; 0.71 vs 0.70, +0.01 [−0.01, +0.02]; +0.18 [+0.15, +0.21]; 0.54, +0.00 [−0.01, +0.02]; 0.04; 0.66, +0.05 [+0.01, +0.08]; 0.58, −0.04 [−0.05, −0.03] | gen/confirm_supplement (CONFIRM.json supplementary contrasts); ledger (added-comparison runs and seconds) |
| round 2: 13 October 2026; layers 25, 13, 6; 13, 19, 25; lr ∈ {1e-4, 3e-4}; λ ∈ {1, 3, 10}; 8 plain, 24 ActReg; seeds 410--412; 600--619; 182 runs, 366 evaluations, 15.6 GPU-hours; 14 October | DESIGN2; cost.md confirm2 row |
| seven of eight, 0.00 to 0.08; 0.26; 6 of 8, 19 of 24; 0.89 vs 0.53; 0.98 vs 0.99 | CONFIRM2.json selection (gen/confirm2_test V columns) |
| 0.71, 0.42, 0.54; +0.29 [+0.24, +0.34], 20 of 20; +0.16 [+0.09, +0.23], 18 of 20; 0.53, 0.42; 0.70, 0.71; +0.18; 0.54 vs 0.58, 0.05, [−0.05, −0.04]; 0.06; +0.06 [+0.01, +0.10]; −0.04 [−0.06, −0.03] | gen/confirm2_test and gen/confirm2_contrasts (CONFIRM2.json) |

## RQ3 (06)

| number | source |
|---|---|
| all numbers in the text (+0.21 [+0.19, +0.23] etc., task intervals, 1.50, 1.00, 1.33, 77% to 100%, 2.27 [1.64, 2.73], 2.12 [1.50, 2.67], 0%, 0.62 vs 0.76, 0.91, 89%, 97%, 0.74, 0.99, 0.73, 1.00, 79%, 93%, 29%, 61%, 0.70, 0.71, 0.29 to 0.68, 0.65 vs 0.66, 0.80 vs 0.72, 0.33 → 0.89, 0.47 → 0.91, 0.20 → 0.04, 0.91, 0.89, 0.09, 4%, 0.00 to 0.09, 0.20 to 0.80, 0.53, 0.78, 0.53, 0.80, 0.20, 0.82 vs 0.91, 0.14 to 0.32, 0.04 to 0.05, +0.01 [+0.00, +0.02], −0.02 [−0.04, +0.01], 20 seeds, 36 tasks, 6/15/15) | eff.md per-model tables (gen/effectiveness_main, gen/effectiveness_difficulty); gen/confirm_secondary (0.14 to 0.32, 0.04 to 0.05); gen/confirm_test (0.82 vs 0.91) |
| LCOM4 of 4, ten or eleven methods; two or three clusters, four or six methods | bench difficulty labels; training corpus (57 two-cluster / 33 three-cluster pairs) |

## Discussion (07)

| number | source |
|---|---|
| tab:relation-results: 0.74, 0.40, +0.35 [0.27, 0.42], 60 runs; +0.19, 12 runs; 0.56 vs 0.44, +0.12 [0.09, 0.14]; +0.12 (T); +0.21, +0.08; 0.56 vs 0.55; +0.08 [0.05, 0.12]; 0.64; 79%, +0.07 [0.01, 0.13]; 0.04 [0.02, 0.06], 0.00; 1.00 → 0.25, 1.00 | RESULTS.json (main-study paired contrasts: protection, sham, directive gain, neutral joint-win); NEXT.md (D-block, E2 Granite cells); select.json (+0.12 on T); gen/confirm_secondary |
| 79% (sham share of the protection at the inherited setting); +0.07 [0.01, 0.13] | RESULTS.json main-study block: sham minus plain (+0.28) over ActReg minus plain (+0.35); ActReg minus sham +0.07 [0.01, 0.13] |
| 0.61 vs 0.55 (plain LoRA vs plain edit, directive joint-win) | RESULTS.md main-study table |
| +0.21, +0.08, +0.08; +0.29, +0.16; 0.70 vs 0.71; 0.05 | gen/confirm_secondary; gen/confirm2_contrasts; gen/confirm_supplement; eff.md qwen7b@2 |
| two of seven, one of six; nine of nine | select.json n_safe/n_settings; gen/confirm_select |
| five of nine, four of nine (safe one-edit ActReg settings, StarCoder2 and Granite, replication); all at lr <= 3e-4, lambda 1 at 1e-4 included, none at 1e-3 | gen/confirm_select (Safe/tried 5/9, 4/9); CONFIRM.json models.sc2_3b / models.granite3b selected.settings: sel.edit.P1.lr0.0001 safe (V_neutral_pass 0.844, 0.989); safe settings sc2_3b = P1/P3/P10 @1e-4, P3/P10 @3e-4; granite3b = P1/P3/P10 @1e-4, P10 @3e-4; every sel.edit.*.lr0.001 safe = false |
| +0.31, +0.13 (ActReg minus sham, neutral pass, Qwen-3B and Qwen-7B); +0.15 (ActReg minus sham, directive joint-win, Granite); +0.01, +0.01 (StarCoder2) | gen/confirm_secondary, rows "Small edit, ActReg minus sham" (neutral pass; directive joint-win) |
| +0.07 [0.01, 0.13] beside the matched-size control; p = 0.13 | RESULTS.json probe_minus_sham_sel_F1 0.0727 [0.0112, 0.1343]; RESULTS3 section 6 (norm penalty vs ActReg, p 0.13) |
| protection at 1e-4: 0.48, 0.63, 0.10, 0.09; at 1e-3: 0.13, 0.16, 0.31 | profile `protection_lr1e-4` 0.4815, 0.6296, 0.1037, 0.08889; `protection_lr1e-3` 0.1253, 0.1569, 0.3132 |
| 0.64 at 3e-4 (plain edit, Qwen-3B) | NEXT.md D-block |
| norm ratios 0.29, 0.59, 0.88, 0.72; 0.85, 0.95, 1.00, 0.96 | RESULTS3 section 2, H1 restraint table |
| +0.35 | RESULTS.json positive control |
| 0.35 to 0.72; 0.005 to 0.020 | RESULTS3 section 2, H2 guidance table (ActReg and plain out_share_u) |
| 0.765 vs 0.788; p = 0.13; 0 of 12; 0.538 | RESULTS3 section 6 (`runs/controls.md`, `runs/controls.json`): norm penalty lam 0.1 median 0.765, ActReg lam 3 0.788, p 0.13, collapsed 0; KL to base lam 0.01 0.538 |
| 3, 11, 5, 17 (layers after the probe layer) | profile `layers_after` |
| operator norm about 0.8; 19 of 20 | RESULTS3 section 2, H3 paragraph |
| 0.62, 0.58, 0.20 (layer check) | gen/confirm_layer Qwen-7B rows |
| p0 0.57, 0.73, 1.00, 0.20; 72 runs per model; 0.05; 0 to 0.1; 0.01; +0.29 vs −0.38; +0.21, +0.08, −0.01, −0.05; 89%, 97%; +0.23 vs +0.21; 0.82 vs 0.91 | select.json base V_pass; confirm.py grid (24 × 3); sens.md; gen/confirm2_contrasts and gen/confirm_primary; eff.md; gen/confirm_test |

## Threats (08) and conclusion (09)

All numbers repeat those above (448 tokens, 0.30, 0.20, 6 easy tasks, 36/30 task
counts, 20 test seeds, 0.69 vs 0.68 removed from 08 in this revision, 5 to 12 runs,
two to seven settings, five runs, three of four gains, eight and two tests), with the
same sources.

## \PCELL placeholders

None. Every number in the text was read from a results file named above or from paper
1; no placeholder was needed.

## Numbers deliberately not used

- `profile` rel_depth (0.6944, 0.8333, 0.4688, 0.8929) uses a zero-based index over the
  number of layers, a convention that differs from Table tab:models (72%, 87%, 50%,
  93%); only `layers_after` is cited, with its definition stated in the text.
- RESULTS3 section 7 (drift prediction) is still pending and is not cited.
- The probe-score shift (+27 vs +0.6, RESULTS3 section 3) was removed from the text in
  the length revision.

| 07 ablation sentence: 18 pairs protected, 0.864 vs 0.758; 9 of 18 vs 8 collapsed | D:ctreg3unsblate.md collapse regime (2026-10-19) |

## Independence and length pass (2026-10-19)

Main text 31 -> 26 pages; new `supplement.tex` -> `supplement.pdf`, 6 pages (same
preamble and `refs.bib`; detail tables S1--S6 with their original captions; the main
text cites them by hardcoded S-number). Both builds: 0 lines starting with `!`,
0 `Overfull`. No number was computed or written anew; every number below was moved or
dropped verbatim.

### Part A: independence from the companion paper

- Removed: all 14 `\citep{cause}` (01, 02, 07 x10, 08, 09) and the bib entry `cause` (plus
  its comment line) from `refs.bib`. `grep -rn -i "companion\|cause}\|cause paper\|
  mechanism paper" sections main.tex` is empty.
- RQ4 removed as a research question: RQ list, Findings and Contributions (01); "RQ4
  takes its findings as given" (02); "Causes" and "Explanation of the selected
  settings" paragraphs (08); companion sentence and "RQ4's associations" (09).
- `sec:whysettings` (07, 66 lines) replaced by the paragraph "Why the settings differ by
  model" at the end of `sec:repl-changes`, labelled as associations over four models.
  Numbers it keeps, all from this paper: 2 of 2 and 9 of 9 safe one-edit ActReg settings
  on Qwen-3B (tab:select, tab:confirm-select); 0.64 at 3e-4 for the plain edit on
  Qwen-3B (sec:grid); 2 of 7, 1 of 6 (stored) and 5 of 9, 4 of 9 (replication) on
  StarCoder2 and Granite, all at lr <= 3e-4, lambda=1 at 1e-4 included, none at 1e-3;
  three edits on Qwen-7B; layers after the probe layer 3 / 11 / 5 / 17 = layers minus
  probe layer from tab:models (28-25, 36-25, 30-25, 32-15).
- Numbers dropped with RQ4 (all from the companion paper's working results; their
  NUMBERS_K rows above are now historical): protections at 1e-4 0.48 / 0.63 / 0.10 /
  0.09 and at 1e-3 0.13 / 0.16 / 0.31; edit-size ratios 0.29 / 0.59 / 0.88 / 0.72 and
  0.85 / 0.95 / 1.00 / 0.96; energy shares 0.35--0.72 vs 0.005--0.020; matched-size
  controls 0.765 vs 0.788 (p = 0.13, 0 of 12) and 0.538; projection ablation 0.864 vs
  0.758, 18 pairs, 9 of 18 vs 8; operator norms 1.35 / 2.20 / 3.59; sham 19 of 20 runs;
  "offset along the probe direction". Kept (this paper's own): the sham's 79% and
  +0.07 [0.01, 0.13] (tab:transfer, tab:relation-results, sec:research).
- Rewritten sentences (before -> after):
  - 01 l.37: "A companion paper studies the cause and the mechanism of the collapse
    [cause]; this paper studies how the fine-tuning is configured per model, and what
    the configured model is worth." -> "The cause and the mechanism of the collapse
    are outside this paper's scope; this paper studies how the fine-tuning is
    configured per model, and what the configured model is worth."
  - 01 Contributions: "(4) A per-model account of the selected settings, as
    associations with properties measured in the companion paper (RQ4)." -> dropped;
    "Section 7 answers RQ4 and draws the implications" -> "Section 7 draws the
    implications"; "answer RQ1 to RQ3" -> "answer the three questions".
  - 02 sec:reuse: "The companion paper [cause] asks what causes the collapse and how
    the term protects the edit; RQ4 takes its findings as given (Section
    sec:whysettings)." -> folded into the scope sentence: "..., and the question of
    what causes the collapse and how the term protects the edit, are outside this
    paper's scope."
  - 07 tab:relation-results, anchor row: "; the companion paper separates the two
    components [cause]" -> dropped (row ends at "Table tab:transfer").
  - 08 "Five weaknesses ... bound what is claimed here." -> intro sentence dropped;
    "Scope" and "Causes" merged: "It does not ask what causes the collapse: why a lower
    learning rate helps ... are outside its scope; where it touches them (Section
    sec:repl-changes), it reports associations over four models and labels them as
    such." "Explanation of the selected settings": "RQ4 relates them to measured
    properties of the models with the companion paper's working values. An account
    that predicts the setting from the model before any run is not claimed." -> "An
    account of why they differ by model, one that would predict the setting from the
    model before any run, is outside this paper's scope and is not claimed."
  - 08 Isolation: "; the companion paper's matched-size control does so on Qwen-3B at
    one setting (Section sec:whysettings)" -> dropped.
  - 08 External: "RQ4's associations are over four models" -> "the associations of
    Section sec:repl-changes are over four models".
  - 09: "StarCoder2-3B and Granite-3B are the two models on which the companion paper
    finds the term's protection largest at the lowest rate, and Qwen2.5-Coder-7B has
    the fewest layers after its probe layer; four models cannot separate these
    associations from other differences [cause]." -> dropped. "more models to test
    RQ4's associations" -> "more models".
  - main.tex header comment: companion-paper note -> independence note.
- Sentences on our earlier study: untouched except 02 sec:p1 first paragraph and 07
  post-table paragraph, shortened with the same numbers and claims (0.65 / 0.53 /
  0.68 / 0.73 / 0.23 / 0.47 / 0.77 kept in 02; 79% and +0.07 remain in the table row
  directly above the 07 paragraph).

### Part B: length

- Moved to `supplement.tex` (original captions; bodies still read from
  `sections/gen/`): S1 tab:compute (03), S2 tab:sens (04), S3 tab:confirm (05), S4
  tab:confirm-secondary (05), S5 tab:confirm2-tests (05), S6 tab:eff-diff (06). Two
  cross-references inside moved tables are hardcoded: tab:confirm "Section
  \ref{sec:rule}" -> "Section 3.6 of the main paper"; tab:eff-diff "Table \ref{tab:eff}"
  -> "Table 10 of the main paper" (checked against main.aux). tab:compute and
  tab:eff-diff were not in the task's candidate list; moved because the text carries
  every number a claim rests on (267.6; 5.8--10.7; 82.8 / 85.5; 86.6 / 13.0 / 73.5;
  the difficulty values quoted in sec:rq3).
- tab:families (03) inlined as one sentence in sec:approaches with all its content
  (3.3e4, 9.8e4, ~1.5e7; LoRA rank 8, alpha=16, q/k/v/o/gate/up/down).
- The replication design (former tab:confirm) restated in prose in
  sec:confirm-design, numbers verbatim (grid, seeds 400--402 / 500--519 appear in the
  kept captions, escalation layers, 25/50/75% depth, Holm over eight, 0.05, -0.05
  bound, 0.30).
- fig:confirm-test moved after the two result paragraphs of 5.2.3; placement [tb].
- Shortened (numbers dropped from one place, still in the text elsewhere):
  - 01 Findings RQ1: "selected on 20% to 56% of the subsets; ... 48% to 62%" and "the
    one-edit ActReg fallback" (still in sec:sensitivity); RQ3 reflowed.
  - 04 Answer to RQ1: "46% to 64%", "20% to 56%", "48% to 62%" (still in
    sec:sensitivity, which now also states "50 random subsets" from the moved caption).
  - 07 sec:repl-changes "role of the direction": "+0.31", "+0.13", "+0.15" (still in
    sec:confirm-res-secondary, now cited); "Confirmed" item reworded.
  - 07 post-table paragraph: 79% and +0.07 [0.01, 0.13] now only in the table row.
  - 07 practice item 4: the two fallback names (still in sec:sensitivity).
  - 06 intro: definition of the two outcomes replaced by a reference to sec:outcomes.
  - 05 Answer to RQ2 last sentence and 03 sec:compute sentence shortened.
- Dropped sentences (no claim lost): 08 "Four/Five weaknesses of an earlier version
  ..." intro sentence; 09 future-work clause on RQ4. No sentence was dropped because it
  would have needed a number not already in the text.
