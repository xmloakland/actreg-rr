# NUMBERS_K.md: sources of the numbers in the text of Paper K

Revised 2026-10-18 after the verifier's pass and the length revision; 2026-10-19 after
the second verifier pass (RQ4 safe-setting facts, sham contrasts by outcome). Every number in
the prose, the captions and the inline tables is listed with the results file it was
read from. Generated table bodies (`sections/gen/*.tex`) are written by the analysis
scripts named in their headers and are not repeated here.

Abbreviations (paths relative to `<root>\actreg_rr` unless given):
- `RESULTS.json` = `runs/RESULTS.json`; `RESULTS.md` = `runs/RESULTS.md` (main study,
  pre-specified; hypothesis table, main-study table, development-split table, LoRA
  collapse check).
- `NEXT.md` = `<root>\actreg_rr_locus\runs_next\NEXT_RESULTS.md` (follow-up experiments:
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
- `profile` = `<root>\actreg3\runs\profile.md`; `RESULTS3` = `<root>\actreg3\RESULTS.md`
  (Paper C, a separate manuscript that this paper does not cite; working results,
  sections 2 and 6; historical rows only, see below).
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
| 60 runs, seeds 100--159; λ = 3, lr = 1e-3; LoRA λ = 0.3, lr = 3e-4; grid λ ∈ {0.3, 1, 3, 10}, lr ∈ {1e-4, 3e-4, 1e-3}; five settings tied; 24 runs, seeds 100--123; five hypotheses, four checks; commit 9d7439e, tag design-freeze-2026-09-30, pre-rewrite hash 07e9609 (2026-10-24: 75536cb named the pre-rewrite commit and no longer resolves; `git cat-file -t 9d7439e` = commit, `git tag -n` lists the tag, pushed); 0.15; 0.56 vs 0.59; seeds 50--55 | design.json (`commit` field 07e9609e...); `git log` of <root>\actreg_rr (9d7439e, 2026-09-30 10:52:59 -0400, "feat: freeze the paper-2 design from the pilot"); RESULTS.md (design and hypothesis table, LoRA collapse check, development-split table for the tie) |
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
| layer experiment: +0.18 [0.04, 0.31], −0.09 [−0.25, 0.08], −0.32 [−0.55, −0.09]; 0.68, 0.62, 0.57, 0.51; 0.61 | NEXT.md L-block contrasts and cells. The layer-25 plain value 0.57 was recomputed on 2026-10-18 as the mean of `summary.pass` over `<root>\actreg_rr_locus\runs_next\qwen3b\cells\nxbench__nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001__s20[0-5]__neutral.json` (0.7576, 0.8182, 0.1667, 0.7576, 0.4091, 0.5152; mean 0.5707) |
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

- (Superseded 2026-10-24, finding 84/99.) `profile` rel_depth (0.6944, 0.8333, 0.4688,
  0.8929) uses the zero-based decoder index over the number of layers; Table tab:models
  now uses this convention (69%, 83%, 47%, 89%) and states it, together with
  `layers_after` (11, 5, 17, 3 = layers minus index, the probe layer and those after
  it) as the column "From probe layer".
- RESULTS3 section 7 (drift prediction) is still pending and is not cited.
- The probe-score shift (+27 vs +0.6, RESULTS3 section 3) was removed from the text in
  the length revision.

| 07 ablation sentence: 18 pairs protected, 0.864 vs 0.758; 9 of 18 vs 8 collapsed (historical, not in the text since 2026-10-19) | `<root>\actreg3\runs\ablate.md` collapse regime (2026-10-19) |

Rows sourced from RESULTS3 in the Discussion table above (+0.07 beside the matched-size control and p = 0.13; protections at 1e-4 / 1e-3; norm ratios; 0.35 to 0.72 and 0.005 to 0.020; 0.765 vs 0.788, 0 of 12, 0.538; operator norm about 0.8, 19 of 20) are historical: the numbers left the text in the independence pass of 2026-10-19 (Part A below) and the rows are kept only as the audit trail.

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

## Review fixes (2026-10-24)

Independent review of 2026-10-23 (findings_sorted.json, Paper K list of TRIAGE.md).
Places are named by file and section/label (line numbers shifted in this pass). Builds
after the pass: main.pdf 28 pages, supplement.pdf 8 pages; both logs 0 lines starting
with `!`, 0 `Overfull`; main.log 0 `Underfull` (after `\raggedbottom`, finding 86).
Title unchanged (user's decision on 52/70/93); the clause "test-free in the sense of
not using the held-out test tasks" was added to the abstract and to contribution (1)
in 01.

| idx | file / place | before -> after |
|---|---|---|
| 50 | 03 sec:study1; 10 Data Availability; this file l.80 | "commit 75536cb" -> "commit 9d7439e, tag design-freeze-2026-09-30; the hash 07e9609 inside design.json names the parent of the freeze commit, the commit current when the design was frozen, in the pre-rewrite history (history rewritten 17 October 2026 for the author identity)". Checked: `git cat-file -t 9d7439e` = commit; the tag exists locally and on origin (`git ls-remote --tags`). |
| 51, 67, 89 | main.tex abstract; 01 Findings RQ2; 09 first paragraph; 07 practice item 5 | Abstract: "at one configuration of one rank-8 activation edit on one model" -> "..., with its main result on one model and an untuned transfer to three others" (paper 1 tab:crossmodel: four models, lambda and alpha "untuned"); "In a replication fixed before its runs" -> "whose rule, seeds and tests were written before its runs"; "than the same edit without the term" -> "than the plain edit"; added "on StarCoder2-3B and Granite-3B the baselines had no safe setting and the winning edit is nearly inert, so the margin there is one of doing no harm" (gen/confirm_select daggers; eff.md same_neutral 0.890 / 0.969); Qwen-7B sentence now "the two pre-specified tests went against it (-0.38, -0.21) [gen/confirm_primary], because the rule gave it one edit against three; a post hoc second round ... (+0.29) ... (+0.16), while at an equal number of edits the term added nothing" [gen/confirm_supplement 0.71 vs 0.70]; "and is safe because it is nearly inert" dropped from the last sentence (said earlier). 07 item 5: "reversed the first round's result" -> "the sign of the test against the plain edit was the opposite of the first round's (+0.29 against -0.38), with the first round's result standing as reported and the margin reflecting the settings the rule chose". |
| 53, 55, 59, 72, 76 | refs.bib actregrr; 10 Data Availability | title -> "Replication package for ``Configuring Activation-Regularized Fine-Tuning per Model: A Test-Free Selection Rule and Its Confirmatory Evaluation on Four Code Models''"; howpublished -> https://github.com/xmloakland/actreg-rr (the repository's `origin`); note -> "Archival DOI to be added in the final version"; Data Availability names the repository URL. |
| 54 | 02 sec:related | wang2025ibcodeft moved out of "without the model's internals" to "one code fine-tuning method penalizes the hidden representations, for generalization against memorization rather than for a quality direction" (arXiv 2510.16022 abstract, checked 2026-10-24); novelty clause -> "none trains the intervention to keep a probe-defined quality direction readable and scores the result on a design metric under executable tests". |
| 56 | 05 sec:confirm-res-primary; tab:confirm-primary caption; 08 Isolation; abstract and Answer to RQ2 | New sentence: on StarCoder2 and Granite the plain edit entered the test stage at its fallback, a three-edit setting, 0.57 and 0.72 on V against p0 0.73 and 1.00, plain LoRA on Granite flagged as well (0.79) [all gen/confirm_select]; the layer check finds the plain single edit unsafe at every depth there [gen/confirm_layer]. Caption: "On Qwen-7B" -> "On StarCoder2-3B, Granite-3B and Qwen-7B the plain small edit has three edits". 08: "differed ... on Qwen-7B" -> "on StarCoder2, Granite and Qwen-7B ..., and only on Qwen-7B did this reverse the sign". |
| 57 | 07 "Why the settings differ by model" | "what sets these two models apart is not the strength of the term but that safety needs a learning rate below the inherited one" -> "among the settings with the term, what separates safe from unsafe on these two models is the learning rate rather than lambda, while the plain edit is unsafe at every rate tried (Table tab:grid), so the term is necessary there and its strength secondary". |
| 58 | 07 sec:repl-changes, LoRA item | "useful on a small edit at or before the probe layer" -> "at the probe layer ...; before the probe layer the result depends on the model (it helps on StarCoder2 and Qwen-7B in the layer check and hurts on Qwen-3B)". |
| 60 | 07 tab:relation-results anchor row; post-table paragraph | "the restraint component dominates: the sham recovers 79% ..." -> "the sham recovers 79% of the protection and the probe direction adds +0.07 ([0.01, 0.13]); why is not asked here"; "where the term acts mostly as a restraint" -> "where a random direction recovers most of it". |
| 61 | 05 sec:confirm-round2; 08 Internal validity | "The one design change" -> "Three design changes: ... the learning rate 1e-3 is dropped from the grid; and LoRA with ActReg and the transferred setting are not re-run" (DESIGN2); 08 adds the same two. (A first wording "at which no option had been safe" was removed before the build: three plain edits on Qwen-7B were safe at every rate in round 1, gen/confirm_select.) |
| 62, 90 | 02 sec:actreg, Probe paragraph | "on 170 refactoring pairs of real Python classes" -> "on the training part of a 120-pair subsample of a 170-pair corpus of real Python classes (96 training pairs, 80/20 split by pair ...)" (paper 1 main.tex l.351-352). |
| 63 | 07 tab:relation-results last row | Left: "One reading offered, and qualified as not covering the whole pattern, ...; per-model tuning was named as the way to separate it from the untuned setting." Right: "Settled by the per-model grid" -> "The per-model grid supports the alternative that study named" (paper 1 main.tex l.678-688). |
| 64 | 03 sec:study1; supplement Table S9 (tab:hyp); new sections/gen/hypotheses.tex | Outcomes of all five hypotheses now reported (new traced rows below). |
| 65 | 03 rule step 4; 05 sec:confirm-design; 05 sec:confirm-res-secondary | delta = 0.05 rationale: "one to two of the 30 validation tasks, and a third of the 0.15 by which the main study required a collapse to show"; non-inferiority margin "one to two of the 36 test tasks"; "These conclusions do not depend on the margin: the lower bound for the small edit with ActReg is -0.01 or above on every model, and the approaches that fail the criterion do so by 0.10 (LoRA with ActReg on Qwen-3B) to 0.63" (gen/confirm_secondary: ActReg lower bounds +0.28, +0.02, -0.01, +0.09; failing: -0.10, -0.51, -0.37, -0.40, -0.56, -0.51, -0.63). |
| 66 | abstract; 01 (Findings RQ2, contribution 2); 03 sec:rule; 05 sec:confirm-design (twice); 09; S3 caption and Rule row; 10 Data Availability; 08 Internal validity | "fixed before any run / in advance" -> "written before any run; the time-stamped evidence is the run ledger, in which each model's selection line (`cf_selected`) precedes its first test run, and no code hash was recorded" (runs_confirm/ledger.jsonl kind `cf_selected`: 2026-10-09T23:01:31 qwen3b, 2026-10-10T12:17:12 sc2_3b, ...). 08: the module entered version control after the runs. |
| 68 | 01 Findings RQ1; 04 sec:selected; 04 Answer to RQ1 | Added: with a third learning rate the replication chose a different setting on Qwen-3B and Granite, in both cases the lowest rate (lambda 10 at 1e-4; lambda 3 at 1e-4, gen/confirm_select, against lambda 3 / lambda 10 at 3e-4 in tab:select); safe on T in both analyses; the choice between neighboring safe settings is not stable. |
| 69 | 03 rule steps 3, 5, 7 | Step 3 "Train a few runs" -> "Train three runs ...; a setting is eligible with at least two completed runs" (confirm.py MIN_SEEDS); step 5 "means compared to six decimals. Break ties by the smaller lambda and then the lower learning rate; a tie that remains between a one-edit and a three-edit setting falls to the one-edit setting, which is listed first" (confirm.py pick(): max over key (round(V_directive_joint, 6), -lam, -lr); rows = select_cells then escalate_cells); step 7 "with the same tie-break". |
| 71 | refs.bib cordeiro2024refactoring | articleno = 3801158 added; note "Just Accepted; published online 10 March 2026, volume and issue not yet assigned" (Crossref record 10.1145/3801158, 2026-10-24). BibTeX still warns about missing pages/numpages, which ACM has not assigned. |
| 73 | refs.bib akter2026evaluatorstress | ACL Anthology record 2026.findings-acl.513 checked 2026-10-24: authors Akter, Shihab, Sharma; Findings of ACL 2026, pp. 10554-10583. Entry unchanged; comment updated. |
| 74 | 02 sec:related | "refactor programs when shown examples [shirafuji, alomar]" -> "on request [alomar] or when shown examples [shirafuji]". |
| 75 | 07 sec:research | hewitt2019control now cited for "consistent with the caution that probe accuracy can overstate what a layer encodes". |
| 77 | refs.bib | wilcoxon1945individual deleted (uncited). |
| 78 | refs.bib header | comment corrected ("upgraded to the published record where one exists; keys kept, so some keys carry a preprint year"). |
| 79 | 02 Probe paragraph | "frozen with their scaler and threshold" -> "frozen with their scaler; ... the gate threshold is set per model as described in Section sec:reuse". |
| 80 | supplement Tables S7 (gen/confirm_layer) and S8 (gen/confirm_supplement); 05 sec:confirm-res-layer and sec:confirm-res-deviations cite them | Opening sentence "six detail tables" -> "nine detail tables". S8 caption refers to Table 7 of the main paper (tab:confirm-test = 7 in main.aux). |
| 81 | 08 Internal validity | "two learning rates and three values of lambda" -> "and, for the small edit, three values of lambda (four for LoRA on Qwen-3B)" (tab:test LoRA ActReg lambda 0.3; grid {0.3, 1, 3, 10}). |
| 82 | 09 | "Every condition that rewrites fails the hard test tasks." -> "fails almost all of the hard test tasks (directive joint-win 0.00 to 0.09)" (gen/effectiveness_difficulty). |
| 83 | this file | l.28-29 "companion paper" -> "Paper C, a separate manuscript that this paper does not cite"; the ablation row's path repaired (it held a BEL and a CR byte in place of two backslashes; removed, so the file is LF throughout); RESULTS3 rows marked historical. |
| 84, 99 | 02 sec:actreg first sentence; tab:models; 07 associations; 03 follow-up paragraph; S7 caption | Convention stated: decoder layers indexed from 0, h_l the output of layer l (the (l+1)-th); the probes' npz `l_star` = 26 is the hidden-state index = decoder index 25 + 1 (modeling.py `self.layer = l_star - 1`). tab:models Depth 72/87/50/93% -> 69/83/47/89% (= 25/36, 25/30, 15/32, 25/28; profile rel_depth 0.6944, 0.8333, 0.4688, 0.8929); new column "From probe layer" 11/5/17/3 (profile layers_after = L - index: the probe layer and those after it). 07: "fewest layers after its probe layer" -> "fewest layers from its probe layer to the output (3, against 11, 5, 17)". 03: "one edit at 72% depth" -> "one edit at the relative depth of Qwen-3B's probe layer (layers 21 and 19 on StarCoder2 and Qwen-7B)" (NEXT.md E3d rows: hidden 22 = layer 21 on sc2_3b, hidden 20 = layer 19 on qwen7b, round(0.72 x L)). S7 caption: layer = decoder index whose output is hidden state round(fL) (confirm.py depth_layers / hidden_to_layer). |
| 85 | 01 first paragraph; 03 sec:outcomes | collapse "(operationally, a training run whose neutral-prompt pass rate is below 0.30)"; "we also call a condition safe on the test tasks when its neutral pass rate is within 0.05 of the base model's". |
| 86 | main.tex preamble | `\raggedbottom` added; Underfull vbox warnings 8 -> 0, page count unchanged. |
| 87, 88 | 05 sec:explore | "+0.63 on StarCoder2 ([0.52, 0.75], 5 runs)" -> "..., paired over the 5 seeds the two settings share, whereas the table's plain value of 0.13 averages all 29 runs" (select.json sc2_3b "edit plain" n 29, seeds 100-123 and 300-304; "edit + ActReg" seeds 300-304). The 5-seed plain mean is not printed because no results file holds it. |
| 91 | 03 sec:study1 | Added: "The five hypotheses were one-sided paired t-tests (two of them equivalence tests) with Holm correction at 0.05"; positive control "that the protection of the small edit exceeds zero (one-sided paired t-test), passed with p < 1e-13" (RESULTS.json checks.1_positive_control p 7.75e-14; analysis.py ttest_1samp alternative="greater"). |
| 92 | tab:eff caption; 06 "Cohesion gain" paragraph; 01 Findings RQ3; 09 | Both intervals defined: over runs = one-sample 95% t interval of the 20 run means around the prompt's deterministic value; over tasks = each of the 36 tasks averaged over the 20 runs, 95% t interval over tasks (eff.md header). 01 and 09 add "[+0.01, +0.41]" (eff.md qwen3b tasks interval). |
| 94 | 08 Conclusion validity | "three of the four gains include zero" -> "three of the four (Granite, StarCoder2 at the transferred setting, Qwen-7B) include zero". |
| 95 | 05 sec:confirm-round2 | "0.54 against 0.58, -0.05 before rounding ([-0.05, -0.04])" -> "0.54 against 0.58 (paired difference -0.05, [-0.05, -0.04]; the rounded means differ by 0.04)". |
| 96 | 04 sec:layer | "three edits are worse than one edit with ActReg" -> "three edits with ActReg at the same lambda = 3 and lr = 1e-3 are worse than one edit with ActReg at that setting" (NEXT.md E3m P3 cells). |
| 97 | 03 sec:compute | "the cost of the stored runs per model and body of evidence" -> "the cost of every body of evidence per model". |
| 98 | 03 "Prompts and decoding"; 02 sec:reuse; 08 Construct validity | "(inherited)" dropped; "the repetition penalty shipped with each checkpoint, recorded in the frozen design: 1.05 for Qwen-3B, 1.10 for Qwen-7B and 1.0 for the other two" (design.json repetition_penalty 1.05 / 1.1 / null / null); "This differs from our earlier study, which set every decoding parameter explicitly, with the repetition penalty at 1.0, after a shipped penalty had perturbed an earlier run of its factorial" (paper 1 main.tex l.456-460; its harness common.py GREEDY_SPEC repetition_penalty=1.0). 02: 0.57 vs 0.77 now attributed to "this prompt wording and decoding". 08: Qwen-7B's base of 0.20 and every result on that model are under the 1.10 penalty; the earlier study's harness audit records that the shipped penalty lowers that model's base neutral pass rate substantially (common.py l.473-485: 0.200 -> 0.567 without it; the value is not printed in the paper because it is not in a results file of this repository). |
| 100 | 04 sec:grid | "The collapse goes with the learning rate in both approaches:" -> "Both approaches collapse at 1e-3 and mostly do not at 3e-4:". |
| 101 | main.tex header and CCS comment; 10 header; supplement header; refs.bib comments | sister-paper and "paper 1 / paper 2" comments scrubbed ("from the authors' earlier study"). grep -i "companion\|cause}\|cause paper\|mechanism paper\|75536cb" over sections, main.tex, supplement.tex: empty. |
| 102 | refs.bib actreg | note -> "Submitted to ACM Transactions on Software Engineering and Methodology; under review, manuscript supplied as supplementary material for review". |

New traced numbers. Table S9's body `sections/gen/hypotheses.tex` is rendered from
`runs/RESULTS.json` (`hypotheses`, written by `harness/actreg2/analysis.py`) by a
formatter that rounds the JSON values (`harness/analysis/fill_hypotheses.py`, added to the repository on 2026-10-24; run it to regenerate sections/gen/hypotheses.tex); the
statements paraphrase the docstring of analysis.py (F1 = small edit, F2 = LoRA,
probe@sel = ActReg at gate rate 0.19, probe@sat = at 0.93, task-only = plain, anchor =
protection).

| number | source |
|---|---|
| H1 -0.03 [-0.10, +0.03], p 0.825, Holm level 0.025, not applicable | RESULTS.json hypotheses.H1 (mean -0.03056, ci95 [-0.0955, 0.0344], p 0.8247, holm_threshold 0.025, status "not applicable (outcome-neutral check 2 failed: no F2 collapse)") |
| H2 -0.00 [-0.08, +0.07], p 0.535, 0.0167, not supported (n = 120) | hypotheses.H2 (mean -0.00316, ci95 [-0.0751, 0.0688], p 0.5345, holm_threshold 0.01667) |
| H3 +0.17 [+0.12, +0.22], p 6.7e-10, 0.01, supported | hypotheses.H3 (mean 0.1687, ci95 [0.1217, 0.2157], p 6.72e-10, holm_threshold 0.01) |
| H4 -0.38 [-0.47, -0.28], p 1.000, 0.05, not applicable (bound 0.20) | hypotheses.H4 (mean -0.3785, ci95 [-0.4732, -0.2838], p 0.99981, holm_threshold 0.05) |
| H5 +0.06 [+0.01, +0.10], p 0.038, 0.0125, not supported; difference demonstrated (bound 0.10) | hypotheses.H5 (mean 0.05505, ci95 [0.00514, 0.10496], p 0.03832, holm_threshold 0.0125, difference "demonstrated") |
| positive control p < 1e-13 | RESULTS.json checks.1_positive_control p 7.7518e-14 |
| 0.57, 0.72, 0.79 (V neutral pass of the flagged fallbacks: plain three edits on StarCoder2 and Granite, plain LoRA on Granite) | gen/confirm_select (CONFIRM.json selection) |
| -0.01 (lowest non-inferiority lower bound of the selected edit, Granite); 0.10 to 0.63 (failing approaches) | gen/confirm_secondary, first block |
| layers 21 and 19 (edit at Qwen-3B's relative probe depth on StarCoder2 and Qwen-7B) | harness/actreg2/nextexp.py (DEPTH_REL = 0.72, depth_hidden, hidden_to_layer: hidden 22 / layer 21, hidden 20 / layer 19) and harness/tests/test_nextexp_e23.py |
| 69%, 83%, 47%, 89%; 11, 5, 17, 3 | profile rel_depth and layers_after (see the superseded entry under "Numbers deliberately not used") |

| verifier 2026-10-24 | 03, 10, this file | the clause on 07e9609 corrected: it is the hash of the parent of the freeze commit (design.json was added by 9d7439e and already contained 07e9609, written by freeze.py as HEAD at freeze time); 07 layer-check sentence now names Granite and qualifies Qwen-3B (joint-win); 03 'one-sided paired t-tests' -> 'one-sided t-tests (paired where both arms vary)'; this file normalized to LF; E3d source row points at nextexp.py and its test; harness/tests/test_fill_hypotheses.py added |

## Advisor round 2 (2026-10-26)

Rewrite for the advisor's instruction of 2026-10-25 (general framing, independent of
ActReg; ActReg one of six approaches). Builds after the pass: main.pdf 30 pages,
supplement.pdf 14 pages; both logs 0 lines starting with `!`, 0 `Overfull`, 0 undefined
references. `rule_compare.md` = `harness/analysis/rule_compare.md` (+ `.json`), written by
`python -X utf8 harness/analysis/rule_compare.py` from the main and next trees (hashes in
its header); `curve_<m>.csv` = `harness/analysis/rule_compare_curve_<model>.csv`. Table
bodies `sections/gen/rule_compare_{summary,qwen3b,sc2_3b,granite3b,qwen7b}.tex` are
written by the same script and are not repeated here. Every number below is new to the
text; every other number in the text keeps its row above.

### Section map (old -> new)

| old | new |
|---|---|
| title "Configuring Activation-Regularized Fine-Tuning per Model: A Test-Free Selection Rule and Its Confirmatory Evaluation on Four Code Models" | working title "Choosing Fine-Tuning Configurations per Code Model from Validation Tasks: A Correctness-Constrained Selection Rule, Its Alternatives and Its Pre-Specified Evaluation on Six Approaches and Four Code Models" (marked %% working title in main.tex and supplement.tex; the user decides) |
| 01 "Our earlier study" / "The starting fact" paragraphs | 01 "The configuration problem" / "This study"; new "Status of the evidence" paragraph (labels pre-specified / exploratory / post hoc / new re-analysis) |
| 02 sec:actreg "Activation-regularized fine-tuning" | 02 sec:approaches-bg "Approaches: residual edits, LoRA and an activation-alignment regularizer" (same equations) |
| 02 sec:related (two paragraphs) | 02 sec:related: "Choosing a fine-tuning configuration" (new; Dodge 2019, Lee 2026, Weyssow 2025, Biderman 2024), "Training on internal representations", "Refactoring with language models" |
| 03 sec:approaches "Four approaches" | "Six approaches, three kinds of trained intervention each run plain and with ActReg" (same counts) |
| 04 title "RQ1: How Can the Configuration Be Chosen per Model?" | "RQ1: How Can the Configuration Be Chosen per Model, and How Does the Rule Compare with Alternatives?"; 4.1 "The inherited rule on the other models" -> "The development-split criterion on the other models"; 4.2 "Alignment strength" -> "Regularization strength"; new 4.6 sec:rules "Alternative selection rules on the same candidates" (tab:rules, Table 4); 4.7 sec:selcost |
| 05 title "RQ2: ... Does ActReg Improve on Its Baselines?" | "RQ2: Under the Rule, How Do the Six Approaches Compare on Held-Out Tasks?"; 5.2 "Confirmatory replication" -> "Pre-specified replication"; 5.2.7 "A second round on Qwen-7B" -> "A post hoc second round on Qwen-7B" |
| 06 title "RQ3: Does the Selected Model Refactor Better, Not Only Safely?" | "RQ3: Safety and Usefulness: Which Selected Configurations Refactor?"; the "Unchanged outputs" paragraph is now first |
| 08 "Isolation of ActReg's contribution" | "Isolation of the regularizer's contribution"; new paragraph "The rule comparison"; external validity opens "Generalization is not established" |
| tables moved to the supplement (main text cites them by S-number) | tab:test (05) -> S16; tab:relation-results (07) -> S15; tab:select (04) -> S17; fig:confirm-test (05) -> Figure S1; new S10-S13 (per-model rule tables), S14 (pick agreement) |
| main-text table numbers after the move | tab:models 1, tab:transfer 2, tab:grid 3, tab:rules 4, tab:confirm-select 5, tab:confirm-test 6, tab:confirm-primary 7, tab:confirm2 8, tab:eff 9 (supplement captions S6 and S8 say "Table 9" and "Table 6 of the main paper"; S15-S17 and Figure S1 hardcode Tables 2, 3, 5 and Sections 2.3, 4.2, 4.4, 5.1, 5.2.3, 7.1) |

### Retired rows (sentence dropped or moved; the row above stays as the audit trail)

- 01: "0.65 vs 0.53 ... 0.73, 0.77, 0.23 (earlier study)" left the introduction (still in 02 sec:p1, same row). "within 0.03 (plain LoRA 0.56 vs base 0.59)" left 01 (still in 03 sec:study1). "+0.35 [0.27, 0.42], 57 of 60, seven times the runs" left 01 (kept in tab:transfer, S15 and 07; 57 of 60 is no longer in the text).
- 02: "the base model itself passed only 0.20" reworded to "passed 0.20" (integrity grep). The scope sentence listing activation steering, best-of-N, reviewer loop, runtime monitor shortened to "other results" (no number).
- 05: tab:test (all rows) moved to S16 unchanged; the figure moved to Figure S1 unchanged. Design paragraph: "with ActReg only where the edit is not after the probe layer" (layer check) dropped from the text (still in S3 and S7 captions).
- 07: tab:relation-results moved to S15 with its cross-references hardcoded; the probe-accuracy sentence shortened (hewitt2019control still cited). Practitioner item 7 folded into the list's closing sentence (same numbers).
- 08: "the weak base model of Qwen-7B" clause shortened; "other wordings or sampling may change its size" dropped (no number).
- 09: rewritten; numbers carried from the rows above (5.8 to 10.7; -0.38, -0.21; +0.29, +0.16; +0.21 [+0.01, +0.41]; 89%, 97%; 0.00 to 0.09); "+0.08 (Granite)" dropped from 09, still in 01/06.

### New rows (abstract, 01, 04 sec:rules, 06, 07, 08, 09, S10-S17)

| number | source |
|---|---|
| 19 groups; 10 multi-candidate; 6 single-candidate; 3 escalated; 2 to 7 candidates per group; 5 to 77 runs behind a setting; >= 3 runs with both prompts; four groups on Qwen-3B, two on each other model | rule_compare.md DESIGN (min runs 3; "Cross-model summary (groups with more than one candidate: 10 of 19; 6 single-candidate groups excluded)"); per-model group headers (candidates 2/2/2/3/1/1 qwen3b; 2/7/1/1 + 1 escalated sc2_3b; 2/6 granite3b; 2/6/1/1 + 2 escalated qwen7b); n per candidate 5 to 77 (max 77 = qwen3b edit plain lr 1e-3) |
| delta 0.05; collapse < 0.3; identity share <= 0.5; bootstrap k = 5, B = 1000, seed 0; budget curve B = 2000 | rule_compare.md DESIGN line |
| unsafe on T: inherited 9, proposed 4, rewrite 4, safety 4, usefulness 8, lowlr 4, none 8, oracles 4 | rule_compare.md cross-model summary, column "unsafe on T" |
| the 4 unsafe groups = the 4 with no T-safe candidate: qwen3b LoRA plain, LoRA + ActReg; sc2_3b edit plain; granite3b edit plain | rule_compare.md group headers "safe on T 0" for exactly these four multi-candidate groups |
| mean T pass 0.49 / 0.49 / 0.51 (proposed / safety / lowlr) vs 0.38 / 0.40 / 0.32 (usefulness / none / inherited); pass oracle 0.53 | summary column "mean T pass": 0.492, 0.489, 0.515, 0.378, 0.400, 0.316, 0.531 |
| regret pass 0.039 [0.02, 0.08], regret joint 0.007 [-0.00, 0.04] (proposed); 0.042 / 0.008 (safety); 0.153 [0.08, 0.17] / 0.030 [0.03, 0.05] (usefulness); 0.131 / 0.084 (none); 0.215 / 0.057 (inherited); 0.016 [0.01, 0.02] / 0.009 [0.01, 0.02] (lowlr); abstract 0.04, 0.01, 0.02 | summary columns "mean regret pass", "mean regret joint" |
| T pass 0.515 vs 0.492 (lowlr vs proposed) | summary "mean T pass" |
| sc2_3b edit plain: proposed picks lr 1e-3 (V pass 0.187 vs 0.107), T pass 0.133 where 0.389 existed; granite3b edit plain: 0.183 where 0.220 existed | rule_compare.md sc2_3b and granite3b "edit plain" candidate and rule tables |
| best on T pass / joint: proposed 8 / 8; lowlr 8 / 6; usefulness 4 / 8 | summary columns "best on T pass", "best on T joint" |
| hit oracle joint: proposed 0.76, lowlr 0.70, safety 0.67, usefulness 0.60 (text: 76%, 70%, 67%, 60%) | summary column "mean hit oracle joint" |
| pick agreement proposed vs safety 0.90 (9 of 10), lowlr 0.80 (8), usefulness 0.60 (6), inherited 0.30 (3), oracle_joint 0.90 (9), oracle_pass 0.60 (6); S14 full matrix | rule_compare.md "Pick agreement" table |
| sc2_3b edit + ActReg: proposed lambda 10 vs safety lambda 3 at 3e-4: T pass 0.806 vs 0.772, joint 0.572 vs 0.556 | rule_compare.md sc2_3b "edit + ActReg" rule table |
| share full pick: proposed 0.80, safety 0.81, usefulness 0.74, lowlr 0.95 (text 80%, 81%, 74%, 95%); per group qwen3b edit + ActReg 0.52, qwen7b edit + ActReg 0.43, granite3b edit plain 0.53 | summary column "mean share full pick"; per-group rule tables, column "share full pick" (R-proposed rows) |
| budget curve: sc2_3b edit + ActReg K = 7, proposed 0.66 (k=1) -> 0.81 (k=7), usefulness 0.62 (k=2), 0.81 (k=7); granite3b K = 6, proposed 0.68 -> 1.00, usefulness 0.68 -> 0.32; qwen7b edit + ActReg proposed 0.23 -> 0.21 | curve_sc2_3b.csv rows "edit + ActReg", R-proposed k=1 0.659, k=7 0.806; R-usefulness k=2 0.621, k=7 0.806; curve_granite3b.csv R-proposed k=1 0.682, k=6 1.000; R-usefulness k=6 0.318; curve_qwen7b.csv "edit + ActReg" R-proposed k=1 0.229, k=6 0.206 |
| matched budget: up to 7 vs 2 settings; proposed = lower rate at every lambda on the 3B models, regret 0; qwen7b lambda 3: 0.272 vs 0.206, lambda 10: 0.256 vs 0.250, regret pass 0.067 and 0.006 | rule_compare.md "Matched budget" tables (sc2_3b, granite3b, qwen3b: R-proposed regret 0.000 at every lambda; qwen7b lambda 3.0 / 10.0 rows) |
| rewrite rule: same cell in all 10 groups; sc2_3b safe settings unchanged 68% and 83% on V; granite3b 95%; sc2_3b lambda 1 at 3e-4: T pass 0.822, unchanged 19%, V pass 0.627 vs threshold 0.683 | rule_compare.md sc2_3b "edit + ActReg" candidates (V unchanged 0.680, 0.827; lr 3e-4 lam 1: V pass 0.627, T pass 0.822, T unchanged 0.189), "rewrite-ok on V 0" headers for sc2_3b and granite3b edit + ActReg; granite3b lam 10 V unchanged 0.947; threshold = base V pass 0.733 - 0.05 = 0.683; agreement R-proposed vs R-rewrite 1.00 |
| the 4 of 10 / 8 to 9 / 9 of 10 in the abstract, 01, 09 | as above |
| S10-S13 base rows: T pass 0.61 / 0.78 / 1.00 / 0.19, T joint 0.33 / 0.58 / 0.69 / 0.58 | rule_compare.md per-model headers (base T pass 0.611, 0.778, 1.000, 0.194; T joint 0.333, 0.583, 0.694, 0.583) |
| 05 sec:rq2 lead: "Table S9" (hypotheses), unchanged body | sections/gen/hypotheses.tex (byte-identical; `git status` clean) |
| 07 practice item 4: 0.13 where 0.39 existed | sc2_3b edit plain, as above |
| refs: Dodge et al. 2019 (EMNLP-IJCNLP, pp. 2185-2194, DOI 10.18653/v1/D19-1224); Weyssow et al. 2025 (TOSEM 34(7), 1-25, DOI 10.1145/3714461); Lee et al. 2026 (arXiv 2602.04998, ICML 2026 workshop posters) | web-verified 2026-10-25: ACL Anthology D19-1224; Crossref 10.1145/3714461; arxiv.org/abs/2602.04998 and icml.cc/virtual/2026/72349, /75869 (workshop posters, not the main conference, so cited as the preprint) |
| 06: 91% and 93% (unchanged share of the same settings' picks on the stored runs, StarCoder2 and Granite); 89% and 97% are the replication's figures | rule_compare.md sc2_3b "edit + ActReg" R-proposed row (unchanged 0.906) and granite3b "edit + ActReg" R-proposed row (0.933); gen/rule_compare_sc2_3b.tex and gen/rule_compare_granite3b.tex "Proposed" rows (91\%, 93\%) = Tables S11 and S12; eff.md same_neutral 0.890, 0.969 |
| 04 budget curve, StarCoder2 usefulness-only: 0.62 at k=2, 0.81 at k=7 (dips once, then climbs; the full curve 0.659, 0.621, 0.630, 0.645, 0.677, 0.729, 0.806) | curve_sc2_3b.csv rows "edit + ActReg", R-usefulness k=1..7 |

## Advisor round 2, second pass (2026-10-26): headline, RQ2 re-cut, loss rule, out of sample

Builds after the pass: see the report. `rule_compare.md/.json` and the gen bodies were regenerated
by the chair (R-loss rule and the section "Out of sample: the confirmatory tree"); the summary and
per-model bodies now carry a "Lowest training loss" row per group. `gen/cost.tex` row label
"Confirmatory, round 2" was changed by hand to "Post hoc round 2" (the generator `cost.py` is
outside the writer's files); numbers untouched.

### Section map (second pass)

| old | new |
|---|---|
| 02 2.2 "What our earlier study established" + 2.3 "What is reused and what is new" | one subsection 2.2 "What is inherited and what is new" (labels sec:p1 and sec:reuse kept); the earlier study's own numbers (0.65 / 0.53 / 0.68 / 0.73 / 0.23 / 0.47 / 0.77; 0.47 vs 0.22, 0.29 vs 0.29, 0.20) left the text (retired; rows in "Background (02)" above are the audit trail) |
| 05 5.2.3 "Test results and primary tests" + 5.2.4 "Secondary contrasts" | 5.2.3 "Outcomes on the test tasks, by approach" (sec:confirm-res-test) and 5.2.4 "The pre-registered contrasts" (sec:confirm-res-primary; tab:confirm-primary table and caption byte-identical) |
| 07 7.1 "Relation to our earlier study" (sec:relation) + Table S15 (tab:relation-results) | removed; one sentence in 7.1 "What replicates across approaches" (sec:repl-changes) keeps "replicate in direction", "findings hold at its setting", +0.35 [0.27, 0.42], 79% and +0.07 [0.01, 0.13] (rows above); 7.2 practice, 7.3 research |
| supplement | S15 = tab:test (was S16), S16 = tab:select (was S17); S14 gains the "Lowest training loss" row and column |

### New rows

| number | source |
|---|---|
| lowest-training-loss rule: unsafe on T 8 of 10; mean T pass 0.355 (text 0.36); T joint 0.421; unchanged 0.005; regret pass 0.176 [0.16, 0.22], regret joint 0.067 [0.05, 0.09]; hit oracle joint 0.45; share full pick 0.85 | rule_compare.md cross-model summary, row R-loss; gen/rule_compare_summary.tex row "Lowest training loss" |
| R-loss picks lr 1e-3 in 9 of the 13 multi-candidate and escalated groups (4 at 3e-4) | rule_compare.md per-group rule tables, R-loss rows (groups with > 1 candidate: 10 group + 3 escalated) |
| agreement: proposed vs loss 0.50 (5 of 10); loss vs inherited 0.80 (8 of 10); S14 R-loss row/column 0.80 / 0.50 / 0.50 / 0.50 / 0.70 / 0.40 / 1.00 / 0.50 / 0.50 | rule_compare.md "Pick agreement" table, row R-loss |
| why no validation loss on V: the benchmark tasks carry no reference refactoring; R-loss = mean diag.loss_final over a setting's runs (CORRECTED 2026-11-05: loss_final is the task loss l_task alone, not l_task + lambda * gate * l_align; see Round 4); no sidecar missing (0 of 344 / 98 / 88 / 98) | rule_compare.md DESIGN block; harness/actreg2/trainer.py |
| out of sample: 24 candidates on Qwen-3B, 36 on each other model; 16 groups; 96 picks over six rules, 60 scored on T, 36 not; 44 of the 80 picks of the five alternatives; agreement with the proposed rule: rewrite 16 of 16, safety 10, usefulness 8, lowest lr 7, loss 3; 24 settings to score (20 test seeds each) | rule_compare.md "Out of sample: the confirmatory tree": per-model headers (candidates 24 / 36 / 36 / 36), the "= proposed" and "scored on T" columns counted per rule over the 16 approach x model groups (R-none excluded), closing lines "Picks scored on T: 60; not scored on T: 36" and "Settings to score for S1b (20 test seeds each): 24" |
| 05 by-approach readout: non-inferiority to the base model, plain edit +0.08 / -0.51 / -0.56 / +0.51, regularized edit +0.29 / +0.03 / -0.00 / +0.13, plain LoRA +0.21 / -0.37 / -0.51 / +0.34, regularized LoRA -0.10 / -0.40 / -0.63 / +0.27; usefulness vs prompt, plain edit +0.01 / -0.30 / -0.25 / -0.04, plain LoRA +0.23 / -0.14 / -0.17 / -0.04, regularized LoRA +0.18 / -0.17 / -0.32 / -0.05 | gen/confirm_secondary.tex (Table S4), first two blocks, columns Qwen-3B / StarCoder2 / Granite / Qwen-7B |
| 05: regularized LoRA T pass 0.51 (2 of 20 collapsed), 0.38, 0.37, 0.47; plain LoRA Qwen-7B 0.53; regularized edit Qwen-7B 0.32 | gen/confirm_test.tex (Table 6) |
| 05/01/09 counts: on Qwen-3B three approaches safe (plain edit, plain LoRA, regularized edit) and two useful (plain LoRA +0.23, regularized edit +0.21); Qwen-7B four safe, none useful; StarCoder2 and Granite one safe (the regularized edit), useful only on Granite (+0.08); plain edit and plain LoRA safe on two models of four; regularized LoRA safe on Qwen-7B only | derived from the S4 rows above (safe = lower bound of the non-inferiority contrast above -0.05; useful = usefulness interval above zero) |
| 07: exceptions to "safe on V -> safe on T": plain LoRA and regularized LoRA on StarCoder2 (safe/tried 1/3 and 2/9 on V; -0.37 and -0.40 on T), regularized LoRA on Qwen-3B (5/9; -0.10) | gen/confirm_select.tex; gen/confirm_secondary.tex |
| 08 easy-T row in prose: conditions that rewrite score 0.35 to 1.00 on the 6 easy test tasks (min 0.35 plain edit Qwen-3B; max 1.00 three edits / plain edit Qwen-7B) and 0.00 to 0.09 on the 15 hard ones | gen/effectiveness_difficulty.tex (Table S6), Easy and Hard columns, rewriting conditions (Same <= 4%; cf. eff.md) |
| 7.2 step 4: lowest-loss rule unsafe in 8 of 10, picks the highest rate in 9 of 13 | as above |
| refs: Rofin, Varre and Flammarion 2026, "(How) Learning Rates Regulate Catastrophic Overtraining", arXiv 2604.13627, comments "COLM 2026" | arxiv.org/abs/2604.13627, checked 2026-10-25 |
| 02 related work: the clause "benchmarks and agents score whether an issue is resolved, not the design" and its four citations (swebench2023, yang2024sweagent, chatdev2023, metagpt2023) dropped, and the Cordeiro et al. bib note shortened, to keep the main text at 30 pages (no number involved; the Crossref check of 2026-10-24 stands in the review-fixes row 71 above) | this pass |

## Advisor round 2, third pass (2026-10-26): the pre-registered contrasts in the supplement; attribution collapsed

No number is new. Moved, with captions, labels and numbers unchanged: tab:confirm-primary (the eight
pre-registered tests; byte-identical to c32ac56) -> Table S17; tab:confirm2 (the post hoc second round
on Qwen-7B) -> Table S18, with the round's design, selection and results text moved verbatim into the
supplement before it; the "two comparisons added" paragraph moved verbatim before Table S8. The main text
keeps one paragraph, 5.2.4 "The pre-registered contrasts" (sec:confirm-res-primary), with the outcomes
and labels: eight tests (+0.22, +0.53, +0.56; +0.09, +0.39, +0.51; -0.38, -0.21), the sham contrasts
(+0.31, +0.13; +0.22, +0.15; +0.01, +0.01; S4), the added comparison (0.71 vs 0.70; S8), the second round
(+0.29, +0.16; S18, S5) and H1-H5 (S9). Section numbers after the move: 5.2.1 design, 5.2.2 safe
settings, 5.2.3 outcomes by approach, 5.2.4 the pre-registered contrasts, 5.2.5 layer check, 5.2.6
deviations and cost (the added comparisons' 3.8 GPU-hours and the second round's 15.6 now stated there);
supplement captions and list updated (S4 -> 5.2.3; S5, S8, S17, S18 -> 5.2.4; S7 5.2.5; Figure S1 5.2.3).
Page 1: the abstract and contribution (1) state the contribution as the correctness constraint, the
lowest-learning-rate rule its simplest instance. Attribution: \citep{actreg} in 01 (once), 2.2 (the
inherited block, with "its findings hold at its setting"), 10 (the archive); Section 3 and 4 say
"inherited"; 08 "the inherited harness pinned it at 1.0" (the audit value is still not printed, as in
row 98). "Went against it ... until a post hoc round" removed from the abstract, 01 and 09; the finding
is stated once, in 5.2.4 (iii).
Main-text table numbers after the third pass: tab:models 1, tab:transfer 2, tab:grid 3, tab:rules 4, tab:confirm-select 5, tab:confirm-test 6, tab:eff 7 (the S6 caption now says Table 7; S8 Table 6, S15 Table 2 and Figure S1 Table 5 unchanged). Main 29 pages, supplement 15.

## Advisor round 2, fourth pass (2026-10-25): headline corrected (lowest safe lr), split sensitivity, ties, ActReg off page 1, layer as a selected quantity

`rule_compare.md/.json` regenerated 2026-10-25 (`python -X utf8 harness/analysis/rule_compare.py`; JSON
byte-identical on a second run), with the new sections "Lowest safe learning rate (K3)", "Sensitivity to the
validation/test split (K4c)", "Ties (K6)" and the re-counted "Out of sample: the confirmatory tree"; new gen
bodies `sections/gen/rule_compare_{lowlr,hardv,ties}.tex` = Tables 5, 6, 7 (new Sections 4.7, 4.8, 4.9), so
tab:confirm-select is Table 8, tab:confirm-test Table 9, tab:eff Table 10 (supplement captions S6, S8 and
Figure S1 updated). The earlier headline "the lowest rate had the lower regret (0.016 against 0.039)" described
a rule that was never run: the coded `R-lowlr` has no correctness filter; it is now labelled "lowest lr,
unconstrained" everywhere, and `R-lowlr-safe` is the rule the text describes. Rows "lowlr" in the second-pass
tables above refer to the unconstrained rule. Alternative count = rows of gen/rule_compare_summary.tex minus
the proposed rule and the two oracles = 8 (rewrite, safety, usefulness, lowest lr unconstrained, lowest safe
lr, lowest training loss, no selection, inherited reference), used in the abstract, contribution (2), 4.6 and
the Answer to RQ1.

| number | source |
|---|---|
| lowest safe lr: unsafe on T 4 of 10; mean T pass 0.489 (text 0.49); T joint 0.479; regret pass 0.042 [0.01, 0.07]; regret joint 0.008 [-0.00, 0.04]; best on T pass 7, on T joint 7; hit oracle joint 0.71; share full pick 0.85; = proposed in 9 of 10 (agreement 0.90), = safety-only in 10 of 10 (1.00); unconstrained lowest lr = proposed in 8 (0.80), = lowlr-safe in 9 (0.90) | rule_compare.md cross-model summary rows R-lowlr-safe and R-lowlr; "Pick agreement" table; gen/rule_compare_summary.tex rows "Lowest safe lr", "Lowest lr, unconstrained" |
| the one group where lowlr-safe and proposed differ: sc2_3b edit + ActReg, lambda 3 vs 10 at 3e-4, T pass 0.772 vs 0.806, joint 0.556 vs 0.572, both safe on T; safe set spans lr [0.0003] | rule_compare.md "Groups where the three picks differ", sc2_3b / edit + ActReg; gen/rule_compare_lowlr.tex row StarCoder2-3B Small edit ActReg |
| unconstrained lowest lr: regret pass 0.016 [0.01, 0.02], joint 0.009 [0.01, 0.02], mean T pass 0.515; its whole advantage over lowlr-safe in T pass = +0.256 summed, all in sc2_3b edit plain (no safe candidate on V; lr 3e-4 T pass 0.389 vs fallback 1e-3 0.133), +0.000 elsewhere; same cell as lowlr-safe in the other 9 groups | rule_compare.md cross-model summary row R-lowlr; "Where the unconstrained lowest lr differs from the lowest safe lr on T pass" (+0.256 / +0.000); "Groups where the three picks differ" sc2_3b / edit plain |
| pooled with the 3 escalated groups (13): T pass proposed 0.462, lowlr-safe 0.459, unconstrained 0.454; regret pass 0.045, 0.048, 0.053; unsafe 5 each | rule_compare.md "Pooled including the escalated groups" |
| escalated Qwen-7B groups: unconstrained picks lr 3e-4 one-edit (unsafe on V) with T pass 0.16 (plain) and 0.21 (ActReg) against the safe three-edit 0.44 and 0.45 | gen/rule_compare_lowlr.tex rows Qwen-7B (esc.); rule_compare.md qwen7b / edit plain (escalated), edit + ActReg (escalated) |
| split sensitivity: V = 30 easy; T = 6 easy + 15 medium + 15 hard; swapped split changes 3 of 10 proposed picks, hard-V (15 medium + 18 easy, seed 0; T' = other 18 easy + 15 hard) 4; lowlr-safe 4 and 4; safety 4 and 4; unconstrained 2 and 2; loss 0 and 0; inherited 0 and 0; proposed unsafe on T' 4 under both; changed picks = other lr at same lambda or neighboring lambda at same lr | rule_compare.md "Sensitivity to the validation/test split (K4c)" (difficulty counts; swapped and hardV summary tables and change tables); gen/rule_compare_hardv.tex |
| LoRA on Qwen-3B: V pass 0.689 (plain) and 0.611 (ActReg) vs base V 0.567, safe on V; T-hard pass 0.071 and 0.108 vs base T-hard 0.667; proposed, safety and lowlr-safe: 3 picks safe on V but unsafe on hard (qwen3b LoRA plain, LoRA + ActReg, qwen7b edit plain (escalated)); mean hard regret 0.104 (13 groups); unconstrained 2 picks, 0.022 | rule_compare.md "Per candidate: V pass (30 easy) against pass on the easy, medium and hard tasks of T" (summary table; qwen3b LoRA plain, LoRA + ActReg, qwen7b edit plain (escalated) blocks); gen/rule_compare_hardv.tex last two columns |
| ties: in-sample 13 groups, 7 with a margin, 4 within 0.03 (granite3b edit plain 0.002, qwen7b edit plain 0.002, qwen7b edit + ActReg 0.007, qwen3b edit + ActReg 0.009), 0 picks changed; OOS 16 groups, 14 with a margin, 5 within 0.03, 4 picks changed, all to 1e-4 (qwen3b edit plain; qwen3b LoRA + ActReg lam 10; sc2_3b edit + ActReg lam 1; granite3b edit plain (escalated)), 0 with a T outcome; tie rule = lowest lr among candidates within 0.03 of the best | rule_compare.md "Ties (K6)" in-sample and out-of-sample tables; gen/rule_compare_ties.tex |
| out of sample re-counted with 7 rules: 16 groups x 7 rules = 112 picks, 70 scored on T, 42 not; alternatives 6 x 16 = 96 picks, 54 scored = 44 of 80 (five earlier rules: rewrite 16, safety 10, usefulness 8, unconstrained lowlr 7, loss 3) + 10 of 16 (lowlr-safe); lowlr-safe differs from the proposed pick in 6 of 16 groups (qwen3b edit plain, edit + ActReg, LoRA + ActReg; sc2_3b edit + ActReg, LoRA + ActReg; qwen7b LoRA + ActReg), none scored; 24 settings to score | rule_compare.md "Out of sample" closing lines ("Picks scored on T: 70; not scored on T: 42 (over 16 models x approaches x 7 rules, R-none excluded)"; "Settings to score for S1b ...: 24"), per-model tables columns "= proposed" and "scored on T", rows R-lowlr-safe |
| "about 7 GPU-hours" for scoring the 24 unselected settings on the stored selection-stage adapters (evaluation only) | NOT in rule_compare.md/json: <root>\actreg3\.claude\work\2026-10-25-advisor-round2\subtasks\07-K-analysis2\NOTES.md ("S1b: 24 settings, 144 cells, 6.93 GPU-h (ledger means per model x family)"); the "(20 test seeds each)" of the earlier text is dropped because the stored adapters are the three selection-stage seeds |
| layer: fixed per model in advance (probe layers 25/25/15/25, tab:models); layer check: fixed layer best on one model of four; Qwen-7B 0.62 at a quarter depth vs 0.20 at the fixed layer; Granite quarter depth joint-win 0.74 vs 0.57 | gen/confirm_layer.tex (Table S7); 5.2.5 text unchanged |
| 01 Findings RQ2: plain edit safe on V on Qwen-3B (2/3) and, with three edits, Qwen-7B (3/6); none on StarCoder2 (0/6) and Granite (0/6); plain LoRA safe on V on Qwen-3B (2/3), StarCoder2 (1/3, 0.72 vs p0 0.73) and Qwen-7B (2/3), none on Granite (0/3); StarCoder2 plain LoRA on T 0.41 vs 0.78 | gen/confirm_select.tex (Table 8, safe/tried column); gen/confirm_test.tex |
| plain edit on StarCoder2 and Granite tested with three edits (L 15, 21, 25 and L 5, 10, 15) | gen/confirm_select.tex Edits column (3); rule_compare.md OOS headers test.edit_plain |
| 01 para 2: Qwen-7B no one-layer setting in the grid reaches the base model's 0.20 | tab:grid (Qwen-7B rows; max 0.19); 4.2 text "no cell reaches the base model's 0.20" |
| 02: the earlier study's calibration moved from 01 to 2.2 (+0.02 to +0.09; development split) | RESULTS.json secondary block (row above, "Abstract and introduction") |
| counts of \actreg / "regulariz" (abstract, 01, 09) before -> after this pass | see the report of this pass (grep -o on the abstract of main.tex, sections/01, sections/09) |

| 2026-10-25 | "about 7 GPU-hours", 144 cells, 24 settings (04 RQ1 answer, 09 conclusion) | harness/analysis/score_s1b_dryrun.txt (score_s1b.py --dry-run; estimate from the confirm ledger mean seconds per cfT cell) | 6.93 GPU-h |

## Advisor round 2, fifth pass (2026-10-30): the out-of-sample comparison written once, from the same-source table (D-12)

Sources: `harness/analysis/rule_compare.md` section "Out of sample: the confirmatory tree", subsections "Out-of-sample
outcomes per rule: every pick scored" (mixed sources) and "Same-source variant: every outcome from the selection-stage
adapters (S1b + S1c)"; `harness/analysis/rule_compare.json` `confirm_oos.outcomes` (mixed) and
`confirm_oos.outcomes.same_source` (same source), each with its `claims` block. Run records: S1b =
`harness/score_s1b.py` (144 cells, 24 settings, 2026-10-26, commit 25c469c, `runs_s1b/score_s1b.out`, END exit=0); S1c =
`harness/score_s1b.py --settings proposed` (96 cells, 16 settings, 2026-10-30, commit 1912d9c, `runs_s1b/score_s1c.out`,
END exit=0); ledger `runs_s1b/ledger.jsonl` (240 lines, one per cell); analysis rerun `runs_s1b/rule_compare_after_s1c.out`.
New table: tab:rules-oos = Table 6 (gen/rule_compare_oos.tex upper block, gen/rule_compare_oos_same.tex lower block), new
Section 4.8 (sec:rules-oos); so tab:rules-hardv is Table 7, tab:rules-ties 8, tab:confirm-select 9, tab:confirm-test 10,
tab:eff 11 (supplement captions of Table S6 / S8 / Figure S1 updated to 11 / 10 / 9); hardv is Section 4.9, ties 4.10,
selcost 4.11. Text rounds to three decimals as in the md; the gen tables round to two.

| number (where used) | source |
|---|---|
| same source, lowest safe lr: mean T pass 0.622 [0.521, 0.731], mean T joint 0.498 [0.446, 0.553], unsafe on T 6, regret pass 0.009 [0.000, 0.024] (abstract, 01 Findings, 4.8, RQ1 answer, 07 step 4, 09, README) | rule_compare.md "Same source, pooled", row R-lowlr-safe; gen/rule_compare_oos_same.tex row "Lowest safe lr" |
| same source, proposed: 0.587 [0.492, 0.691], 0.512 [0.461, 0.564], unsafe 7, regret pass 0.044 [0.012, 0.091] (same places) | same table, row R-proposed; gen row "Proposed" |
| same source, unconstrained lowest lr 0.623 / 0.502, unsafe 6, regret pass 0.009 (0.008681 in json); safety only 0.613 / 0.506, unsafe 6, regret pass 0.018; usefulness only 0.492 / 0.490, unsafe 10; lowest training loss 0.465 / 0.454, unsafe 11; inherited outcome in 5 of 16 groups, unsafe 5, T pass 0.257 (4.8; abstract and 01 and 09 use 0.623, 10, 11, 6) | same table, rows R-lowlr, R-safety, R-usefulness, R-loss, R-inherited; json same_source.claims.constraint_does_the_work (regret_pass_unconstrained, unsafe_unconstrained) |
| paired, proposed minus lowest safe lr: T pass -0.035 [-0.079, -0.003] (text "0.035, [0.003, 0.079]" in the lowest safe rate's favor), T joint +0.013 [-0.013, 0.043]; 6 groups differ, 0 cross-source; proposed better / worse on T pass 1 / 5, on T joint 3 / 3 | rule_compare.md same-source "Proposed minus each rule, paired over the 16 groups", row R-lowlr-safe; json same_source.claims.lowest_safe_lr_equals_proposed (delta_T_pass -0.034722, ci [-0.078718, -0.003472]) |
| paired, proposed minus unconstrained lowest lr: T pass -0.035 [-0.082, 0.001], joint +0.010; minus safety only: -0.026 [-0.072, 0.008]; minus usefulness only: +0.095 [0.025, 0.178], joint +0.021 [-0.032, 0.102]; minus lowest loss: +0.123 [0.057, 0.202], joint +0.058 [-0.014, 0.143] (4.8, RQ1 answer) | same paired table, rows R-lowlr, R-safety, R-usefulness, R-loss |
| the six differing groups: four at 3e-4 for the objective (qwen3b edit plain, qwen3b LoRA + ActReg, sc2_3b edit + ActReg, sc2_3b LoRA + ActReg), two at 1e-4 with another lambda (qwen3b edit + ActReg, qwen7b LoRA + ActReg); qwen3b LoRA + ActReg proposed 0.528 (unsafe) against lowest safe lr 0.852 (4.8; 07 step 4 "the objective's one extra unsafe group") | rule_compare.md same-source "Groups where the lowest safe lr and the proposed rule differ" |
| three readings (same source): lowest safe lr = proposed DOES NOT HOLD; constraint does the work DOES NOT HOLD (proposed 7 unsafe and regret 0.044 against 6 and 0.009 unconstrained lowest lr, 6 and 0.018 safety); unconstrained wins only where nothing is safe HOLDS: safe-V group sc2_3b LoRA plain -0.056 (lowlr minus lowlr-safe, T pass), no-safe-V groups granite3b LoRA + ActReg +0.111, granite3b edit plain (escalated) -0.046 (4.8 "The three in-sample readings, tested"; 01 and RQ1 answer "worse ... in the one group where they differ and a safe candidate exists") | rule_compare.json confirm_oos.outcomes.same_source.claims (holds false / false / true; groups_safe_V, groups_no_safe_V) |
| groups with no candidate safe on V: 4 of 16 (sc2_3b edit plain (escalated), granite3b edit plain (escalated), granite3b LoRA plain, granite3b LoRA + ActReg) (4.8 Reading) | rule_compare.md "Per group: candidates with an outcome ..." column "cands (safe V)" = (0) |
| mixed first pass: proposed 0.569 / 0.499; lowest safe lr 0.610 / 0.492; paired proposed minus lowest safe lr T pass -0.041 [-0.091, -0.004]; unconstrained lowest lr 0.623, paired -0.054 [-0.107, -0.011] (4.8 "First pass"; 08 "same ordering") | rule_compare.md "Pooled over the 16 groups" and its paired table, rows R-proposed, R-lowlr-safe, R-lowlr; gen/rule_compare_oos.tex |
| T pass minus own V pass over scored settings: -0.134 test-stage outcomes (18 settings), -0.090 selection-stage outcomes (24 settings) (4.8 "First pass"; 08) | rule_compare.md mixed "Caveat on every difference above" |
| bootstrap over groups, B = 2000, seed 0, one group draw shared by every rule; regret against the best candidate with an outcome in the group (4.8, Table 6 caption) | rule_compare.md mixed subsection header paragraph |
| replication selection stage: 24 candidates on Qwen-3B, 36 on each other model; 16 groups; seeds 400-402; test stage 20 seeds (500-519) (4.8) | rule_compare.md "Out of sample: the confirmatory tree" per-model headers and tree paragraph |
| 240 evaluation cells = 144 (S1b, 24 settings) + 96 (S1c, 16 settings) (01 contribution 2, 4.8, RQ1 answer, README) | runs_s1b/score_s1b.out and score_s1c.out ("144 done", "96 done", END exit=0); runs_s1b/ledger.jsonl 240 lines |
| SUPERSEDED, FALSE (see sixth pass): ~~alternatives' definitions fixed before any of their picks had a test outcome (01 Status, 4.8, 08)~~ | git log of harness/analysis/rule_compare_rules.py: last commit 25c469c (2026-10-25 19:15 -0400); S1b ran at that commit from 2026-10-26 05:58 (score_s1b.out START line; first ledger line) |
| ties, out of sample: 4 picks changed, 3 with a T outcome: qwen3b edit plain 0.79 vs proposed 0.69; sc2_3b edit + ActReg 0.78 vs 0.80; granite3b edit plain (escalated) 0.47 vs 0.44; qwen3b LoRA + ActReg lambda 10 not scored (4.10) | rule_compare.md "Ties (K6)" out-of-sample table (header "4 picks changed (3 with a T outcome)"); gen/rule_compare_ties.tex lower block |
| 2026-10-30 | GPU-hours: S1b estimated 6.93 (text 6.9), 144 cells (4.8, RQ1 answer) | harness/analysis/score_s1b_dryrun.txt ("gpu_hours": 6.93, basis mean seconds per cfT cell in the confirm ledger) |
| 2026-10-30 | GPU-hours: S1c estimated 5.03 (text 5.0), 96 cells (4.8, RQ1 answer) | harness/analysis/score_s1c_dryrun.txt ("gpu_hours": 5.03) |
| superseded by this pass: "54 of 96 picks scored", "70 of 112", "none of those 6 picks is scored", "about 7 GPU-hours ... pending", "no rule beats another where a safe candidate exists" (abstract, 01, 4.6, 4.7, RQ1 answer, 08, 09) | removed from the text; the fourth-pass rows above stay as the record of what was then said |

## Advisor round 2, sixth pass (2026-10-30): reframe (what evidence configuring needs), number-check fixes

Same sources as the fifth pass. The fifth-pass row "alternatives' definitions fixed before any of their picks had a test
outcome" is WRONG and superseded here: 70 of 112 picks (54 of the 96 picks of the six alternatives other than the
inherited reference) are settings the replication's test stage had already scored; the out-of-sample comparison was first
reported in commit c32ac56 (2026-10-25 11:47 -0400) and R-lowlr-safe committed in 25c469c (2026-10-25 19:15 -0400). What
is true: the S1b (from 2026-10-26 05:58) and S1c (2026-10-30) selection-stage outcomes were produced after every rule was
fixed (01 Status, 4.8 design paragraph, 08 "The rule comparison"). Sign convention from this pass: every paired
difference is the other rule minus the joint-win objective (so lowest safe lr +0.035 [0.003, 0.079]; json stores
proposed minus rule, so the signs are flipped from rule_compare.md/json). "Proposed" in the gen tables = the joint-win
objective (pre-specified) in the text.

| number (where used) | source |
|---|---|
| lowest safe lr minus joint-win: T pass +0.035 [0.003, 0.079], T joint -0.013 [-0.043, 0.013]; unconstrained lowest lr +0.035 [-0.001, 0.082]; safety +0.026 [-0.008, 0.072]; usefulness -0.095 [-0.178, -0.025], joint -0.021 [-0.102, 0.032]; loss -0.123 [-0.202, -0.057], joint -0.058 [-0.143, 0.014] (4.8, RQ1 answer, 07 step 4, 08, abstract, 09, README) | rule_compare.md same-source paired table (proposed minus rule), signs flipped |
| picks above 1e-4 over the 16 OOS groups: usefulness 8 (1e-3 in 5), lowest loss 12 (1e-3 in 8), joint-win 7 (never 1e-3), lowest safe lr 3 (never 1e-3), unconstrained lowest lr 0 (1e-4 in all 16); inherited 1e-3 in all 5 groups with an outcome (4.8 "What separates the rules", RQ1 answer, 01, abstract, 09) | rule_compare.md OOS per-model tables, column "pick", rows per rule (counted from the per-model tables by a one-off script that was not kept; recount from the column "pick"); inherited: rule_compare.json confirm_oos.outcomes.groups[*].rules.R-inherited.lr |
| inherited: 5 of 5 groups with an outcome unsafe (abstract "5 of 5", 01, 09, README) | rule_compare.json confirm_oos.outcomes.groups[*].rules.R-inherited.unsafe_T (all true); md same-source pooled R-inherited unsafe 5 |
| 01 example, Qwen-3B plain edit: development split, lowest loss and usefulness all pick lr 1e-3, T pass 0.463 (text 0.46), 1 of 3 runs collapsed; base T pass 0.611 (text 0.61); lowest safe lr 1e-4, T pass 0.787 (text 0.79); all from the selection-stage runs (S1b) | rule_compare.md OOS Qwen-3B table rows "edit plain" R-usefulness, R-loss, R-lowlr-safe; header "base ... T pass 0.611"; json groups["qwen3b / edit plain"].rules.R-inherited (lr 0.001, T_neutral 0.463, s1b) |
| check's benefit as a filter: one group, sc2_3b LoRA plain, -0.056 (unconstrained minus lowest safe); +0.065 summed for the unconstrained rate in the two no-safe-V groups (+0.111 granite3b LoRA + ActReg, -0.046 granite3b edit plain) (4.8, RQ1 answer, 08) | rule_compare.json confirm_oos.outcomes.same_source.claims.unconstrained_wins_only_where_nothing_is_safe (groups_safe_V, groups_no_safe_V, sum_delta_no_safe_V 0.0648) |
| ties, same source: tie pick vs joint-win pick T pass 0.787 vs 0.704 (qwen3b edit plain), 0.778 vs 0.806 (sc2_3b edit + ActReg), 0.472 vs 0.519 (granite3b edit plain, escalated) (4.10) | json same_source.paired_vs_proposed.R-lowlr-safe.groups_differ (qwen3b edit plain proposed 0.7037, sc2_3b edit + ActReg proposed 0.806); R-lowlr.groups_differ granite3b edit plain (proposed 0.519, other lr 1e-4 L 5,10,15 0.472 = the tie pick, md "Ties (K6)" row granite3b) |
| 01 Findings: "a quarter of the groups" = 4 of 16 with no safe candidate on V | rule_compare.md mixed per-group table "cands (safe V)" (0) in 4 rows |
| 01, 09: layer check 0.62 at a quarter depth vs 0.20 at the fixed layer on Qwen-7B (also RQ1 answer) | 05 layer check text; gen/confirm_layer.tex (Table S7) |

## Advisor round 2, seventh pass (2026-10-30): no-safe groups, tie intervals, precision

| number (where used) | source |
|---|---|
| the 4 OOS groups with no candidate safe on V: sc2_3b edit plain (escalated, 6 candidates incl. three-edit settings, 0 safe), granite3b edit plain (escalated, 6, 0), granite3b LoRA plain (3, 0), granite3b LoRA + ActReg (9, 0); LoRA edits every layer, so no escalation exists; text: nothing in the searched space is safe, ship none (abstract, 01 What is new and contribution 1, 4.8 Reading, RQ1 answer, 07 step 4, 09, README) | rule_compare.md mixed "Per group" table, column "cands (safe V)" |
| joint-win tie stated with its interval: lowest safe lr minus objective -0.013 [-0.043, 0.013] (abstract, 09, README) | rule_compare.md same-source paired table row R-lowlr-safe (+0.013 [-0.013, 0.043], proposed minus rule), sign flipped |
| out of sample seven alternatives (R-none in-sample only; R-inherited partial coverage) (01 contribution 2) | rule_compare.md same-source pooled table rows (no R-none row) |

## Round 3 (2026-11-03): configuration studies (K1-K8, S6, S7) answering Q4 and Q5

New text: 03 paragraph "Configuration studies" (sec:factors-design); 04 new subsections 4.12 "How the learning rate
acts" (sec:lr-route), 4.13 "Which other configuration choices matter" (sec:factors), 4.14 "Layers chosen by probe
accuracy, and single layers" (sec:layers-probe), new Table 9 (tab:factors) and a new paragraph at the end of "Answer
to RQ1"; abstract; 01 RQ1 wording, RQ1 findings, contribution (5), status label "Frozen-prediction studies"; 07 step 2,
step 5, researchers paragraph; 08 scope, new paragraph "The configuration studies", construct, internal, external,
conclusion validity; 09 new paragraph and future work; 10 data availability; supplement Tables S19-S23
(tab:factors-s4, -diag, -s5, -s6, -s7) and the main-paper table numbers it hardcodes (eff 11->12, confirm-test 10->11,
confirm-select 9->10, because tab:factors is now Table 9).

Abbreviations (paths relative to `<root>\actreg_rr\runs_factors`):
- `DESIGN` = `DESIGN.md` (S4, diag, S5, fullft; K1-K8; selection rule; third-seed rule; tag `factors-design-v1`,
  commit f0fd789); `DESIGN_s6` = `DESIGN_s6.md` (tag `s6-design-v2`, 039b4b6); `DESIGN_s7` = `DESIGN_s7.md` (tag
  `s7-design-v1`, d9c3802).
- `kr` = `k_report.json` (`kr.k1` ... `kr.k8`, `kr.secondary`, `kr.missing_third_seed`, `kr.inputs`); `kr.md` =
  `k_report.md` (verdicts, Readings, K tables, "Secondary outcomes" table, "Missing").
- `s6` = `s6_report.json` / `s6_report.md` (seeds 700-701); `s6t` = `s6_third_seed.json` (S6-2 on 700-702).
- `s7` = `s7_report.json` (per-layer `rows`, `s7_1`..`s7_4`).
- `pr` = `probe_rank/<model>.json`; `boot` = `probe_rank/<model>_boot.json`.
- `third` = `third_seed/{s4,s5,fullft}_rule.json`; selection code `harness/actreg2/factors_report.py` `select()`
  (no safe lr -> the lowest lr), `ref_of()` (fullft reference = F1).
- Supplement Tables S19-S23 were written by `paper/manuscript/gen_round3_tables.py` (run from
  `paper/manuscript`: `python gen_round3_tables.py <out_dir>`; output identical to the bodies in supplement.tex)
  from `kr.secondary` (S19), `kr.k2.per_model.<m>.neutral_t_pass` / `edit_norm` (S20), the `kr.md` "Secondary outcomes"
  table plus `kr.k4.per_level.<set>.lowest_safe_lr` (safe column) and `kr.k8.selected` (S21),
  `s6.selected.per_model.<m>.curves.{directive_joint,neutral_pass}` (S22), and `s7.<m>.rows` (S23); each cell is that
  key's value to 3 decimals (edit norms to 2).

### Design facts (03 sec:factors-design, 4.12-4.14 design sentences, 08)

| number / fact (where used) | source |
|---|---|
| task loss only (lambda 0), Adam, constant lr, batch 1, 200 steps, seeds 700 701; V first 30, T last 36; selection = highest V directive joint among lrs with V neutral pass >= base V neutral pass - 0.05, ties lower lr | DESIGN "Common" |
| no safe lr -> the lowest lr enters (K studies); s6: enters at 3e-4 (its lower lr) | factors_report.py `select()`; DESIGN_s6 "Analysis" (intention to treat) |
| third seed 702: S5/fullft levels whose V-selected T joint differs from ref by < 0.15; S4 at the two lrs bracketing each model's largest drop; fullft reference = F1 (DESIGN names none) | DESIGN "Third seed rule"; factors_report.py `ref_of()`; third/fullft_rule.json (`ref: fullft.qwen1p5b.F1`) |
| s6 third seed only for S6-2 if its CI straddles 0 after 700-701 | DESIGN_s6 "Third seed rule (v2)"; s6.md "Third-seed rule (v2)" (fires: True) |
| missing cell fx__qwen1p5b__full@all__bs1__st200__lr0.0001__s702, non-finite gradient, not imputed | kr.md "Missing"; kr.missing_third_seed |
| bootstrap: 95% percentile over the 36 T tasks, B = 10000, seed 20261103, paired across cells; s6 hierarchical (draws, seeds, tasks) | kr.md "Readings"; kr.inputs.bootstrap; s6.md "Readings" |
| tags factors-design-v1, s6-design-v2, s7-design-v1 committed before any cell | `git log -1 <tag>` in <root>\actreg_rr (f0fd789 2026-10-30 22:46 -0400; 039b4b6 2026-10-31 19:26 -0400; d9c3802 2026-11-02 15:20 -0500); DESIGN headers "frozen ... before any study cell" |
| S4: F1 7 lrs 3e-5..2e-3 on 4 models; F2 6 lrs 3e-5..1e-3 on qwen3b, sc2_3b; T only | DESIGN "S4 dense learning rate" |
| diag: F1, qwen3b and sc2_3b, lr {2.5e-4, 5e-4, 1e-3, 2e-3}, 800-step run evaluated at 100/200/400/800; diagonal (2e-3,100), (1e-3,200), (5e-4,400), (2.5e-4,800); two seeds | DESIGN "diag route test"; kr.md Readings ("diag has no third seed") |
| S5 levels and lrs; batch {4,8} at 200 examples seen, lr x sqrt(b); locus probe-3, probe+3, last; LoRA all/probe/last {1e-4,3e-4,1e-3}; one-layer full FT {3e-6,1e-5,3e-5,1e-4} | DESIGN "S5 factors" |
| probe layer 25 on qwen3b and sc2_3b, so probe-3 = 22, probe+3 = 28; last layer 35 and 29 | Table 1 (03) probe layers; layer counts 36 and 30 |
| fullft: Qwen2.5-Coder-1.5B-Instruct, all weights, 8-bit Adam, fp32 master, lr {3e-6,1e-5,3e-5,1e-4}; F1 at layer 19 (~0.72 depth, no probe); all-layer LoRA {1e-4,3e-4,1e-3} | DESIGN "fullft" |
| 35 cells and 11 levels per model (K3) | kr.k3.per_model.<m>.n_cells 35, n_levels 11 |
| s6 arms: top k {1,3,5,10,15}, random 3 draws k {1,3,5,10}, last k {1,3,5}, all; lr {3e-4, 1e-3} | DESIGN_s6 "Arms" |
| s6 minimum detectable gap about 0.15-0.18 | DESIGN_s6 "Analysis" (Resolution) |
| s7: LoRA r8 one layer, every layer of qwen3b (36) and sc2_3b (30), lr 3e-4, seed 700, T; SE about 0.08, differences below about 0.2 not read | DESIGN_s7 "Arms", "Resolution" |
| E1-E3 wording (S7-1..S7-3) | DESIGN_s7 "Question" |
| 17 predictions: 5 held (K3, K5, K8, S7-1, S7-4), 10 not held (K1, K2, K4, K6, K7, S6-1, S6-4, S6-5, S7-2, S7-3), 2 not resolved (S6-2, S6-3) (01 contribution 5, 09) | kr.md Verdicts; s6.md Verdicts and s6t.verdict; s7.held |
| verdicts on point estimates except where a prediction names an interval (Table 9 caption) | kr.md Readings ("Held / not held is decided on the point estimates"); DESIGN_s6 S6-2/S6-3 (intervals) |

### 4.12 How the learning rate acts (K1, K2, route, length), Table 9 rows K1-K2

| number (where used) | source |
|---|---|
| K1 not held, 0 of 4 models; Spearman(lr, T neutral pass), lr >= 1e-4: -1.000, -0.943, -0.486, -0.928 (qwen3b, sc2_3b, granite3b, qwen7b); neutral falls held on all 4 | kr.md K1 table; kr.k1.per_model.<m>.spearman_lr_neutral_pass_lr_ge_1e-4.value, held_neutral_falls |
| "the rise on 1, the inner peak on 1" (Table 9) | kr.k1.per_model: held_copyex_rises True only sc2_3b; held_peak_inside True only qwen7b |
| neutral pass 1e-4 -> 2e-3: 0.833 -> 0.139 (qwen3b), 0.741 -> 0.194 (sc2_3b) | kr.secondary s4.qwen3b.F1.lr0.0001 / lr0.002 neutral_pass; s4.sc2_3b.F1.lr0.0001 / lr0.002 |
| joint-win peaks: sc2_3b 0.625 at 3e-5; granite3b 0.519 at 3e-5; qwen3b 0.514 at 2e-3, 0.500 at 3e-5, 0.306 at 2e-4; qwen7b 0.611 at 1e-3 (neutral 0.028 there), range 0.509-0.611 | kr.k1.per_model.<m>.t_directive_joint_by_lr; kr.secondary s4.qwen7b.F1.lr0.001 neutral_pass 0.028 |
| copy-excluded refactor rate 0.64-1.00 in every S4 cell; equal to the harness refactor rate in every record | kr.secondary s4.* copyex (min 0.639 s4.qwen3b.F2.lr0.001); refac == copyex for all 152 entries (checked by script) |
| copy-excluded rise 5e-4 minus 3e-5: -0.074, +0.005 [-0.139, 0.148], -0.116, 0.000 | kr.k1.per_model.<m>.copyex_rise_5e-4_minus_3e-5 |
| pass without refactor at most 0.153 (sc2_3b, 3e-5) and at most 0.065 elsewhere (granite3b 3e-5) | kr.secondary s4.* pass_norefac |
| refactor-and-fail 0.22 to 0.99 of a cell | kr.secondary s4.* fail_refac (min 0.222 s4.sc2_3b.F1.lr3e-05; max 0.986 s4.sc2_3b.F2.lr0.001) |
| strict refactor 0.031 on average over the 139 distinct cells (152 entries, 13 duplicate keys shared between s4 and s5), at most 0.176 (also 08 construct) | kr.secondary strict (mean over distinct entries 0.0309; max 0.1759 s5.qwen3b.bs8.lr0.0003); "strict refactor ~3%" in the brief |
| K2 not held; qwen3b range on diagonal 0.500, at 200 steps 0.514, ratio 0.973 [0.846, 1.132], Spearman(edit norm, pass) -0.854 [-0.935, -0.696]; sc2_3b 0.097, 0.333, ratio 0.292 [0.081, 0.818], -0.478 [-0.878, -0.091]; "per-step size matters" | kr.md K2 table and note; kr.k2.per_model.<m> |
| edit norm changes at most 0.43 from 100 to 800 steps on qwen3b (1e-3: 2.81 -> 3.23); 1.36 to 4.23 across lrs at 200 steps | kr.k2.per_model.qwen3b.edit_norm ("0.001@100" 2.805, "0.001@800" 3.232; "0.00025@200" 1.364, "0.002@200" 4.229) |
| training length: neutral pass changes at most 0.18 from 100 to 800 steps at every lr on qwen3b and at 3 of 4 lrs on sc2_3b (max 0.181 at 1e-3, both models); sc2_3b at 2.5e-4: 0.611 -> 0.181 | kr.k2.per_model.<m>.neutral_t_pass (Table S20) |
| diag two seeds | kr.inputs.diag_seeds [700, 701] |

### 4.13 Which other configuration choices matter (K3-K8), Table 9 rows K3-K8

| number (where used) | source |
|---|---|
| K3 held: eta-squared lr within level 0.700 vs level 0.300 (qwen3b), 0.778 vs 0.222 (sc2_3b); differences 0.400 [0.278, 0.501], 0.556 [0.461, 0.633] (4.13, abstract, 01, 07, 09, RQ1 answer) | kr.md K3 table; kr.k3.per_model |
| lr spans a factor of ten or more within every level | DESIGN S5 lr grids ({1e-4..1e-3}, x sqrt(b) for batch; {3e-6..1e-4} for one-layer full FT) |
| s6 at each lr unselected: qwen3b arms below base - 0.10: 1 at 3e-4 (top15), 12 of 13 at 1e-3; sc2_3b 12 of 13 at 3e-4, 13 of 13 at 1e-3 | s6.md "Sensitivity: both lrs unselected", S6-5 basis rows for lr 0.0003 and 0.001 (13 arms per model: top 1,3,5,10,15; last 1,3,5; random 1,3,5,10; all) |
| K6 not held: qwen3b bs4 joint +0.139 [0.000, 0.278], neutral +0.111 [-0.074, 0.287]; bs8 joint +0.056, neutral +0.139 [-0.046, 0.324]; sc2_3b bs4 +0.056, +0.074; bs8 joint +0.153 [-0.051, 0.352], neutral +0.065; 4 of 8 above 0.10, 7 of 8 intervals include 0, the eighth starts at 0.000 | kr.md K6 table; kr.k6.per_model (qwen3b bs4 joint lo 1.1e-16) |
| K5 held: qwen3b probe minus probe-3 -0.194 [-0.333, -0.065], minus probe+3 -0.083 [-0.222, 0.046]; sc2_3b +0.139 [-0.009, 0.296], -0.208 [-0.394, -0.014] | kr.md K5 table; kr.k5.per_model |
| probe-3 has no safe lr on either model; T neutral pass 0.213 (qwen3b), 0.481 (sc2_3b); base T neutral 0.611, 0.778 | kr.k4.per_level s5.<m>.F1@probe-3 (lowest_safe_lr null); kr.md Secondary s5.qwen3b.F1@probe-3 neutral 0.213, s5.sc2_3b.F1@probe-3 0.481; s7.<m>.base_t_neutral_pass |
| K7 not held: qwen3b one-layer minus all, T neutral pass -0.014 [-0.181, 0.167] (probe), -0.014 [-0.194, 0.171] (last); lift lr probe 1e-4 = all 1e-4; sc2_3b +0.380 [0.259, 0.509], +0.417 [0.269, 0.565]; no lift lr for any sc2 placement | kr.md K7 table; kr.k7.per_model (lowest_lift_lr_T; all_layer_lowest_lift_lr_T null on sc2_3b) |
| one-layer full FT selected at 3e-6 in 3 of 4 levels (qwen3b layer@last at 3e-5) | kr.md Secondary s5.<m>.layer@{probe,last} lr |
| K8 held: full minus F1 T joint +0.009 [-0.111, 0.130]; full minus F2 -0.236 [-0.375, -0.102]; drop at 3e-5 0.602 [0.444, 0.759] (seeds 700-702), at 1e-4 0.611 [0.444, 0.778] (seeds 700-701); base T neutral 0.611 | kr.md K8 table; kr.k8 |
| full FT has no safe lr on V, enters at 3e-6; F1 no safe lr (1e-4 enters); LoRA safe at 3e-4 | kr.k8.selected (full lr 3e-6 safe False; F1 1e-4 False; F2 3e-4 True) |
| T joint 0.222 (full), 0.213 (F1), 0.458 (LoRA); T neutral 0.296, 0.269, 0.417 | kr.md Secondary fullft.qwen1p5b.{full,F1,F2} |
| K4 not held: 14 of 22 = 0.636; among levels with a safe lr 0.875 (14 of 16); 6 levels with no safe lr (qwen3b bs4, F1@probe-3; sc2_3b ref, F1@probe-3, F2@last, layer@last); exceptions qwen3b F2@probe 0.167 [0.028, 0.306], layer@probe 0.102 [0.000, 0.222] | kr.md K4 table; kr.k4 (n_within 14, share 0.636, share_among_levels_with_a_safe_lr 0.875) |
| batch levels keyed by the bs-1 lr they were scaled from (S21 caption) | kr.md Readings (K6) |

### 4.14 Layers chosen by probe accuracy, and single layers (S6, S7), Table 9 rows S6-1..S7-4

| number (where used) | source |
|---|---|
| protocol: 120-pair sample, 96 training pairs (24 held out), standardized logistic regression, 5-fold GroupKFold by pair, 5 repeats; rank by mean C0 AUC | DESIGN_s6 "Ranking"; pr.<m> n_train_pairs 96, n_holdout_pairs 24, repeats 5 |
| AUCs reproduce paper 1 exactly at its four layers on all four models; 0.976 at qwen3b probe layer (hidden 26) | pr.<m>.stage0_check (paper1 == sweep at hidden 8/14/20/26, granite 8/16/24/30); qwen3b "26": 0.97588 |
| Spearman(rank, depth): qwen3b -0.918, qwen7b -0.935, sc2_3b -0.760 (granite -0.257, not quoted) | pr.<m>.spearman_rank_vs_depth |
| qwen3b top five 32, 34, 33, 35, 29; sc2_3b top layer 20 | pr.<m>.ranking |
| granite AUC >= 0.999 at 25 of 32 layers | pr.granite3b.per_layer c0_auc (counted by script) |
| top-15 AUC span 0.953-0.995 (qwen3b), 0.985-0.993 (sc2_3b) | pr.<m>.per_layer c0_auc at ranking[:15] |
| mean Jaccard top-k: qwen3b k1 0.29, k3 0.45; sc2_3b 0.12, 0.17, k5 0.23; rule < 0.5; 100 resamples | s6.md "How the claim reads"; boot.<m>.by_k.<k>.mean_jaccard, b 100, rule_noise_jaccard_below 0.5 |
| qwen3b reads as deepest-k vs random-k | s6.md "How the claim reads" |
| S6-2 2 seeds: -0.027 [-0.113, 0.061] (trigger only); 3 seeds: -0.057 [-0.133, 0.020], 90% [-0.120, 0.007], not resolved; per model qwen3b k1 -0.012, k3 -0.031; sc2_3b -0.127, -0.059 (abstract, 01, 4.14, RQ1 answer, 08, 09, Table 9) | s6.md Verdicts (S6-2); s6t.pooled_gap_1_3, s6t.per_model_gap, s6t.verdict |
| S6-3 not resolved: qwen3b Gap(10) -0.042, 90% [-0.153, 0.065]; sc2_3b -0.139, 90% [-0.296, 0.014] | s6.md Gap tables k = 10 |
| S6-1 not held: all - top1 0.028 [-0.194, 0.222], all - random1 0.046 (qwen3b); 0.208 [0.000, 0.472], 0.162 [-0.028, 0.343] (sc2_3b) | s6.md "all - top(1)", "all - random(1)" lines |
| S6-4 not held: k* top 1 (qwen3b), 15 (sc2_3b) | s6.md k* lines |
| S6-5 not held: qwen3b random10 0.486, top15 0.444 (2 arms); sc2_3b 12 arms incl. all 0.542, top1/3/5 0.083, top10 0.056, random 0.292-0.454; last1 0.806 not below | s6.md Verdicts S6-5 basis; curves "T neutral pass" |
| base T: qwen3b neutral 0.611, joint 0.333; sc2_3b 0.778, 0.583 | s6.md curve headers; s7.<m>.base_* |
| sc2_3b every arm below base in joint-win, 0.236-0.514 | s6.md sc2_3b "T directive joint" curve (min last3 0.236, max all 0.514) |
| qwen3b last1 joint 0.167, top1 0.431, Gap_last(1) 0.264 [0.083, 0.444]; top1 = layer 32 | s6.md qwen3b curves and Gap_last; pr.qwen3b.ranking[0] |
| S7-1 held: Spearman(AUC, T joint) -0.04 (p 0.82), -0.16 (p 0.39); partial on depth 0.05, -0.08 | s7.<m>.s7_1 (spearman, p, partial_depth) |
| S7-2 not held: last-3 mean 0.611 vs median 0.667 (qwen3b), 0.667 vs 0.486 (sc2_3b) | s7.<m>.s7_2 |
| S7-3 not held: Spearman(C2 gain, harm) -0.05, -0.09 | s7.<m>.s7_3.spearman_gain_harm |
| Spearman(AUC, harm) sc2_3b -0.06 | s7.sc2_3b.s7_3.spearman_auc_harm (-0.0636) |
| S7-4 held: sc2_3b layer 20 harm 0.750, rank 1 of 30; not independent (shared key with s6 top1) | s7.sc2_3b.s7_4 |
| single-layer T neutral pass range 0.333 (L29) - 0.972 (L9) qwen3b; 0.028 (L20) - 0.889 (L25) sc2_3b (also abstract 0.03-0.89, 01, 07, 09) | s7.<m>.rows t_neutral_pass |
| fragile band sc2_3b layers 19, 20, 21: 0.167, 0.028, 0.083 vs base 0.778 | s7.sc2_3b.rows[19..21].t_neutral_pass; base_t_neutral_pass |
| probe layer 25 single-layer neutral pass 0.861 (qwen3b), 0.889 (sc2_3b) | s7.<m>.rows[25].t_neutral_pass |

### RQ1 answer, 07, 08, 09, 01, abstract (restatements)

| number (where used) | source |
|---|---|
| all restated values (0.700/0.300, 0.778/0.222; 0.028-0.889; 0.380, 0.417; +0.009; 0.602, 0.611 "0.60 or more"; -0.057 [-0.133, 0.020]; 14 of 16, 6 of 22) | rows above |
| 08: K8 upper end 0.130 vs line 0.10; S6-1 sc2 lower ends 0.000 and -0.028 vs 0.10; K1 rise interval [-0.139, 0.148] | kr.k8.full_minus.F1.hi; s6.md all - top(1) / all - random(1) sc2_3b; kr.k1.per_model.sc2_3b.copyex_rise_5e-4_minus_3e-5 |
| 08 internal: joint-win of the small edit highest at an end of its seven rates on three of four models | kr.k1.per_model.<m>.peak_lrs (qwen3b 2e-3, sc2_3b 3e-5, granite3b 3e-5; qwen7b 1e-3 interior) |
| 07: LoRA forgets less (citation only) | \citep{biderman2024lora} (already in refs.bib) |

### Verifier wording pass (2026-11-03)

Wording only; no new analysis. 04 sections 4.12-4.14 moved verbatim to `sections/04b_rq1_config.tex` (input from 04;
numbering unchanged). Classifiers vendored: `harness/actreg2/fx_classify.py` (fx_cells points at it), checked identical
to the run-time import on 1410 stored records of `runs_factors/*/cells` by `harness/tests/test_fx_classify.py`.

| number / fact (where used) | source |
|---|---|
| K8 first part met on the point estimate only: +0.009 [-0.111, 0.130] crosses 0.10 -> "not shown to be more useful" (abstract, 01, 4.13, RQ1 answer, 09) | kr.k8.full_minus.F1 |
| 11 single-layer cells (F2@L<d>, lr 3e-4, s700) evaluated before tag s7-design-v1 (2026-11-02 15:20 -0500): qwen3b 13, 25, 27, 32, 35; sc2_3b 6, 12, 13, 20, 25, 29; of 66 (03, Table 9 caption, 4.14, 08, S23 caption) | `runs_factors/ledger.jsonl`, first `fx_eval` line of each `fxT__fx__<m>__F2@L<d>__bs1__st200__lr0.0003__s700__*` key (earliest 2026-10-31T17:48:11) against the tag time |
| S7-2 differences 0.056 (0.667 - 0.611) and 0.181 (0.667 - 0.486), below the design's 0.2 | s7.<m>.s7_2; DESIGN_s7 "Resolution" |
| S7-1 \|rho\| <= 0.16, no interval in the report | s7.<m>.s7_1 (spearman, p, partial_depth only) |
| K2 sc2_3b ratio 0.292 [0.081, 0.818] met on the point estimate (< 0.5), fails on rho -0.478 > -0.6; qwen3b ratio 0.973 | kr.k2.per_model.<m> (held_range, held_norm) |
| copy-excluded refactor 0.639 to 1.000 per dense-grid cell (4.12, RQ1 answer, 08, 09) | kr.secondary s4.* copyex (min s4.qwen3b.F2.lr0.001 0.6389, max 1.000) |
| batch 4 / 8 at 200 examples seen = 50 / 25 optimizer steps (4.12, 4.13) | DESIGN "S5 factors" (batch {4,8} at 200 examples seen) |
| seeds per cell: s5 53 of 70 on 3 seeds, fullft 6 of 10, s4 16 of 40, diag 2 seeds (08) | kr.secondary `seeds` lengths (counted by script); kr.inputs.diag_seeds |
| AUC 0.976 (plain GroupKFold, paper 1's estimator) vs 0.972 (mean C0 over 5 repeats, the ranking and Table S23) at qwen3b layer 25 | pr.qwen3b.stage0_check["26"]; pr.qwen3b.per_layer["25"].c0_auc |
| s6_third_seed.json supersedes s6_report's two-seed S6-2 (10) | s6t (seeds 700-702); s6.md "Verdicts" (seeds 700-701) |

## Round 4 (2026-11-05): criteria from practice (K-B), task-loss wording, extractor sensitivity (K-A)

Sources added: `pr4` = `runs_gap/practice/report.json` (+ `report.md`; design `runs_gap/practice/DESIGN.md`,
tag `practice-design-v1`, report commit 08da0e9); `ex4` = `runs_gap/extract_audit/report.json` (+ `report.md`);
`cmp4` = `runs_gap/extract_audit/compare.json`. ClassEval and LoRA-rank studies are not in this round.

### Section map (round 4)

| change | where |
|---|---|
| `sections/04_rq1_rule.tex` split verbatim (no wording change in the move): 4.6-4.7 -> `sections/04a_rq1_rules.tex`, 4.8-4.11 -> `sections/04a_rq1_rules_oos.tex`, both input from 04 before 04b; numbering unchanged | 04 |
| R-loss definition corrected: the logged loss is the task loss alone (no alignment term), also for ActReg runs; the row "why no validation loss on V" (Advisor round 2, second pass) wrote `l_task + lambda * gate * l_align`, which is the trainer's objective, not the logged quantity | 04a sec:rules Design |
| new paragraph "Two criteria from practice" | 04a_rq1_rules_oos, sec:rules-oos, after "What separates the rules" |
| one sentence in the RQ1 answer | 04 "Answer to RQ1" |
| loss-based-rule sentence of the rule-comparison threat rewritten (validation loss, early stopping, default rate) | 08 sec:threats-scope "The rule comparison" |
| new paragraph on the extractor bound | 08 sec:threats-construct, last paragraph |
| new supplement section and Table S24 (tab:extract), file `sections/supp_extract.tex`; intro "twenty-three" -> "twenty-four" | supplement |
| new reference dettmers2023qlora (QLoRA, NeurIPS 2023, arXiv 2305.14314) for the 2e-4 default | refs.bib |

### New rows: R-loss wording (04a, 08)

| number / fact (where used) | source |
|---|---|
| R-loss reads `diag.loss_final`, the last step's task loss `l_task`; the trainer appends `l_task.item()` to `losses`, not `l_task + lam * gate * l_align` (04a, 08) | `harness/actreg2/trainer.py` lines 105-131 (`losses.append(float(l_task.item()))`), 161 (`"loss_final": losses[-1]`); `runs_gap/practice/DESIGN.md` "What is stored"; ex4.side_findings[2] |
| no validation loss and no intermediate checkpoint stored; every outcome is the last checkpoint, step 200 (4.8, 08) | DESIGN.md "What is stored"; pr4 report.md "Definitions" (validation loss and early stopping: not computable) |

### New rows: criteria from practice (4.8 sec:rules-oos, RQ1 answer, 08)

| number (where used) | source |
|---|---|
| design and three predictions frozen before any pick was computed | DESIGN.md header ("Written 2026-11-04, before any pick of the new criteria below was computed"); tag practice-design-v1 |
| late loss = per run mean of loss_trace_every20[5:] (steps 100-180) and loss_final (step 199), mean over the candidate's runs | pr4.definitions["P-loss-late"] |
| default = grid rate nearest 2e-4 on a log scale (3e-4), smallest lambda stored there, one edit, no search; 2e-4 the common LoRA default (QLoRA) | pr4.definitions["P-default"]; DESIGN.md criteria table |
| in-sample grid holds only 3e-4 and 1e-3 (default = the lower stored rate) | DESIGN.md "Grid fact" |
| PB1 held: late loss picks a rate >= the objective's in 10 of 10 groups, strictly higher in 6; threshold >= 5 of 10 | pr4.PB1 (n_at_least_as_high 10, n_strictly_higher 6, n_groups 10, held true, threshold ">= 5 of 10") |
| PB2 held: unsafe 8 vs 4; mean T pass 0.342 vs 0.492 (gap 0.150); threshold >= 2 more unsafe and >= 0.05 lower | pr4.PB2 (unsafe_late 8, unsafe_proposed 4, mean_T_pass_late 0.34199, mean_T_pass_proposed 0.49235, pass_gap 0.1504, held true) |
| final-loss rule 8 groups and 0.355 (comparison in 4.8) | pr4.rows.reference["R-loss"].in_sample (unsafe_T 8, mean_T_neutral 0.35522); = rule_compare.md row R-loss (Advisor round 2, second pass) |
| late loss out of sample, same source: outcome in 14 of 16 groups, 10 unsafe, mean T pass 0.468 [0.370, 0.566] | pr4.rows.practice["P-loss-late"].oos_same_source_pooled (n_groups 14, n_groups_total 16, unsafe_T 10, mean_T_neutral 0.46759, T_neutral_ci [0.36971, 0.56614]) |
| PB3 not evaluable: default setting has a T outcome in 5 of 16 groups, design requires >= 8 (4.8, RQ1 answer, 08) | pr4.PB3 (n_groups 16, n_covered 5, threshold "covered >= 8 ..."); report.md PB3 row "not evaluable" |
| default in sample (descriptive): 5 of 10 unsafe, mean T pass 0.497 | pr4.rows.practice["P-default"].in_sample (unsafe_T 5, mean_T_neutral 0.49737) |
| RQ1 answer restatement: 10 of 10, 8 vs 4, 0.342 vs 0.492, "both frozen predictions held", default not evaluable (5 of 16), validation loss and early stopping not stored | rows above |
| 08: "default learning rate not evaluable out of sample, 5 of the 16 groups" | pr4.PB3 n_covered 5 |
| reference rows reproduce the stored rule_compare.json | pr4.reference_reproduces_stored.ok true |

### New rows: extractor sensitivity (08 sec:threats-construct, Table S24)

| number (where used) | source |
|---|---|
| quirk: unfenced code followed by stray fences -> the regex matches the empty text between two markers, "" parses, extract_code returns "" | `harness/actreg2/gap_extract_audit.py` module docstring; `harness/actreg2/codeutil.py` extract_code |
| raw model text stored: 0 of 288,324 records | ex4 report.md section 1 ("records with raw text: 0 of 288324"); ex4.scan.per_study.<study>.raw_text all 0 |
| 3,803 of 288,324 empty (1.32%) (08, S24) | ex4.scan.per_study (sum of n and empty); ex4.n_flipped 3803; report.md section 2 row "all" |
| per study (S24): runs 85,800 / 985 / 1.15%; runs_next 51,216 / 1,372 / 2.68%; runs_confirm 63,768 / 221 / 0.35%; runs_confirm2 12,012 / 60 / 0.50%; runs_s1b 8,640 / 20 / 0.23%; runs_factors 66,888 / 1,145 / 1.71% | ex4.scan.per_study.<study>.n, .empty; report.md section 2 |
| by model: Qwen-3B 3,453, Qwen-7B 343, StarCoder2 5, Qwen2.5-Coder-1.5B 2, Granite 0 (08, supplement text) | ex4.by_model_prompt, neutral[0] + directive[0] summed over studies per model (computed 2026-11-05 by a one-line script; totals 3,803) |
| upper sandbox counts every empty extraction as test pass and joint-win; frozen sandbox reproduces RESULTS, CONFIRM, CONFIRM2, effectiveness, rule_compare (k_report not, see open items) | ex4.reproduction; report.md section 4 |
| OOS same-source mean T pass: lowest safe lr 0.622 -> 0.625; objective 0.587 -> 0.594 (08, S24) | ex4.headline "OOS same-source mean T pass, R-lowlr-safe" (frozen 0.62211, upper 0.625) and "..., R-proposed" (0.58738, 0.59375) |
| OOS paired lowest safe lr minus objective +0.035 -> +0.031 (S24) | ex4.headline "OOS objective - lowest safe lr, T pass" (frozen -0.03472, upper -0.03125), sign flipped to "lowest safe minus objective" |
| OOS unsafe groups 6 / 7 / 11 -> 6 / 7 / 10 (S24) | ex4.headline "OOS same-source unsafe groups", R-lowlr-safe, R-proposed, R-loss |
| in-sample objective mean T pass 0.492 -> 0.490, unsafe 4 -> 5; in-sample lowest training loss unsafe 8 -> 8 (S24) | ex4.headline "In-sample objective, mean T pass", "In-sample objective, unsafe groups", "In-sample lowest training loss, unsafe groups" |
| every pre-registered test of the replication stays significant (08, supplement text) | ex4.headline "Replication <m>: primary tests all significant (edit)" True/True for 4 models; cmp4.CONFIRM.frozen_vs_upper lists every changed leaf of CONFIRM: no `significant` field changes, the only primary-test changes are p / p_holm of qwen3b edit (upper p_holm 7.7e-7) and qwen7b LoRA (upper p_holm 6.5e-7) |
| no selection of the replication changes: 0 of 64 (08, supplement text) | ex4.decide_changed 0, ex4.decide_total 64 |
| K1-K8 verdicts unchanged (08, supplement text) | ex4.headline "Configuration prediction K<i> held" frozen = upper for i = 1..8 |
| replication ActReg - plain edit, T pass: qwen3b 0.217 -> 0.203; sc2_3b 0.533 -> 0.533; granite3b 0.557 -> 0.557; qwen7b -0.379 -> -0.344 (S24) | ex4.headline "Replication <m>: ActReg - plain edit, T neutral pass" |
| second round Qwen-7B ActReg - plain edit +0.289 -> +0.285 (S24) | ex4.headline "Round 2 Qwen-7B: ActReg - plain edit, T neutral pass" |
| main study positive control +0.348 -> +0.324 (S24) | ex4.headline "Positive control: ActReg - plain edit, neutral pass" |
| H3 +0.169 -> 0.110; p 6.7e-10 -> 6.6e-6 (08, S24); "still supported": 6.6e-6 below its Holm level 0.01 | ex4.headline "H3: F2 task-only - prompt-only, directive joint-win" (0.16869, 0.11035) and "H3 p" (6.72e-10, 6.57e-06); Holm level 0.01 from gen/hypotheses.tex (Table S9) |
| Qwen-7B inherited rule +0.02 (+0.024) -> -0.009 (could change sign) (08, S24); StarCoder2 +0.081, Granite +0.087 unchanged (S24) | ex4.headline "Inherited rule, ActReg - plain, <m>" |
| RQ3 Qwen-3B selected edit minus prompt alone, joint-win +0.21 (0.210) -> 0.15 (0.154) (08, S24) | ex4.headline "Effectiveness qwen3b: edit+ActReg joint-win - prompt only" (0.20972, 0.15417) |

### Open items noted in this round, not acted on in the manuscript

- ex4.side_findings[0]: the stored `runs_factors/k_report.json` is not reproduced by the current code on the current
  tree (27 numeric fields; e.g. K3 qwen3b 0.400 [0.278, 0.501] stored, cited above for 4.13, vs 0.363 [0.244, 0.464]
  now), because 129 seed-702 cells were written after it; verdicts unchanged. RESOLVED 2026-11-05 (commit 89e0061): the stored
  values are the ones the K design defines; S6 third-seed cells at qwen3b L25 (= probe layer) shared a training key with
  s5.qwen3b.F2@probe and leaked in. The fixed selection reproduces all 2094 analytic values (runs_gap/k_repro/k_report.json).
- `harness/analysis/rule_compare_rules.py` docstring still says R-loss includes the alignment term (code side; not
  changed in this round).

## Round 5 (2026-11-05): the rule comparison on ClassEval (K-G1, K-G1-NI, K-G3)

Sources, all at commit 147e13c (paths relative to `<root>\actreg_rr`): `ce` = `runs_gap/classeval/heldout/report.json`
(+ `report.md`); `ce448` = `runs_gap/classeval/heldout/report_trunc448.json` (+ `report_trunc448.md`); `celed` =
`runs_gap/classeval/heldout/ledger.jsonl` (31 cells; `run.log` ends `END exit_code=0`); `ceD` =
`runs_gap/classeval/DESIGN.md` (tag `classeval-confirm-design-v1`, commit 2080f0d; unchanged at 147e13c); `ceB` =
`bench_classeval/BUILD.md`, `ceL` = `bench_classeval/LICENCE.md`, `ceM` = `bench_classeval/manifest.json` (unchanged
at 147e13c). The ClassEval smoke results (`bench_classeval/smoke/smoke.md`) are not used.

### Section map (round 5)

| change | where |
|---|---|
| new subsubsection 4.8.1 "On an external benchmark (ClassEval)", `sec:rules-classeval`, at the end of 4.8 (a subsubsection, so 4.9-4.14 keep their numbers) | `sections/04a_rq1_rules_oos.tex` |
| abstract: one clause appended to the last sentence | `main.tex` |
| findings (RQ1 exploratory) clause; status-of-evidence sentence | 01 |
| one sentence in the first paragraph; last sentence of the RQ2 paragraph qualified | 09 |
| external validity: ClassEval scope, merged tasks, budget; conclusion validity: its interval resamples tasks | 08 |
| data availability: ClassEval files and licence | 10 |
| new supplement section and Table S25 (`tab:classeval`), file `sections/supp_classeval.tex`; intro "twenty-four" -> "twenty-five" | supplement |
| new reference du2023classeval (ClassEval, arXiv 2308.01861) | refs.bib |

### New rows (4.8.1, abstract, 01, 08, 09, 10, Table S25)

| number / fact (where used) | source |
|---|---|
| 41 held-out tasks: 19 natural, 22 merged (4.8.1, 08, S25) | ceB "Counts" (HELD-OUT 19 / 22 / 41); ce.descriptive.base/neutral.natural_pass[1] 19, merged_pass[1] 22, n 41 |
| natural = ClassEval class with own LCOM4 >= 2; merged = two cohesive (LCOM4 = 1) classes fused, union of suites | ceB "Two kinds of task" |
| design, predictions, analysis committed and tagged before any held-out generation; stored adapters, no training | ceD "Status" and "Why" |
| scope: Qwen2.5-Coder-3B, neutral prompt only, 1,024 new tokens; ClassEval classes longer than v3's (median 280 / 508 vs 134 tokens) | ceD "Scope", "Generation and scoring"; ceB "Size cap and generation budget" |
| seeds 400-402, paired by seed; LoRA plain same pick, d = 0 by construction, not scored | ceD "Scope" item 2 and its table; ce.K.inherited (LoRA plain, neutral_pass null) |
| hierarchical bootstrap, groups fixed, tasks shared, seeds paired, B 10,000, seed 20261104 | ce.K.K-G1.contrast.method, .b, .seed |
| K-G1 +0.012 [-0.057, +0.083], not resolved (abstract, 01, 4.8.1, 09, S25) | ce.K.K-G1.contrast.estimate 0.012195, lo -0.056911, hi 0.083333; ce.K.K-G1.verdict "not resolved" |
| v3 value of the same estimand +0.111; per group edit plain +0.083 (0.787 - 0.704), edit + ActReg +0.037 (0.935 - 0.898), LoRA + ActReg +0.324 (0.852 - 0.528), LoRA plain 0 (4.8.1, 09, S25) | ceD "v3 counterpart of this estimand" |
| result sentence wording fixed in advance | ceD "The result sentence is fixed now" |
| per group: edit plain +0.073, edit + ActReg -0.049, LoRA + ActReg +0.024, LoRA plain 0; better in 2 of 3 differing groups, worse in 1 (4.8.1, S25) | ce.K.K-G1.contrast.per_group (0.073171, -0.048780, 0.024390, 0.0); n_differ 3, n_a_better 2, n_a_worse 1 |
| per-arm mean neutral pass: edit plain lr 1e-4 0.488 / lr 3e-4 0.415; edit + ActReg lam 3 0.480 / lam 10 0.528; LoRA + ActReg lr 1e-4 0.244 / lr 3e-4 0.220 (S25) | celed n_pass per cell / 41, mean over s400-402 (computed 2026-11-05 by a one-line script: 60/123, 51/123, 59/123, 65/123, 30/123, 27/123); the differences reproduce ce per_group |
| natural / merged: per group +0.070 / +0.076, -0.035 / -0.061, +0.018 / +0.030, 0 / 0; mean +0.013 [-0.075, +0.105] / +0.011 [-0.064, +0.087] (S25, descriptive) | ce.K.K-G1_by_kind.natural / .merged |
| comparison lines: groups also resampled [-0.085, 0.122]; groups only [-0.030, 0.055] (B 2,000) (S25 text) | ce.K.K-G1.contrast.groups_resampled (lo -0.085366, hi 0.121951); .groups_only (lo -0.030488, hi 0.054878, b 2000) |
| K-G1-NI not resolved (lower end -0.057 < -0.05, estimate > -0.05) (4.8.1, S25) | ce.K.K-G1-NI.verdict "not resolved"; rule in ceD "Predictions" |
| 448 tokens: K-G1 -0.016 [-0.053, +0.020], not resolved; point estimate changes sign; per group edit plain +0.008, edit + ActReg -0.016, LoRA + ActReg -0.057, LoRA plain 0; K-G1-NI not resolved (4.8.1, 08, 09, S25) | ce448.K.K-G1.contrast (estimate -0.016260, lo -0.052846, hi 0.020325; per_group 0.008130, -0.016260, -0.056911, 0.0); ce448.K.K-G1.verdict; ce448.K.K-G1-NI.verdict |
| "a direction change at 448 is reported as a budget dependence" | ceD "Sensitivity" |
| 16-group headline +0.035 [0.003, 0.079] not re-estimated | ceD "Analysis" (Paper K) ; existing rows for +0.035 |
| K-G3 held on the point estimate (the rule), interval shown: objective's edit + ActReg (lam 10, lr 1e-4) minus base +0.065 [-0.130, +0.260]; base 0.463 (4.8.1, 09, S25) | ce.K.K-G3.per_model.qwen3b (estimate 0.065041, lo -0.130081, hi 0.260163, safe true, weak_base false); ce.K.K-G3.verdict "held"; ce.base.qwen3b.neutral.test_pass 0.463415 |
| K-G3 at 448: +0.008 [-0.130, +0.146], held, base 0.220, flagged weak (base below 0.30) (4.8.1, S25) | ce448.K.K-G3.per_model.qwen3b (0.008130, -0.130081, 0.146341, safe true, weak_base true); ce448.K.K-G3.verdict; ce448.base.qwen3b.neutral.test_pass 0.219512 |
| unsafe on ClassEval = mean neutral pass below base - 0.05 | ceD "Outcomes" |
| directive prompt, K-G2, K-G4, other three models out of scope (trimmed design) | ce.K.K-G2.verdict, ce.K.K-G4.verdict "out of scope (trimmed design, DESIGN.md)"; ceD "Scope" item 1 and "Cut with the scope" |
| per-criterion (descriptive), 1,024: Proposed 3 / 0.388 / 1; Proposed + rewrite 3 / 0.388 / 1; Safety only 2 / 0.366 / 1; Usefulness only 2 / 0.374 / 1; Lowest lr 3 / 0.404 / 1; Lowest safe lr 3 / 0.404 / 1; Lowest training loss 1 / 0.220 / 1 (S25) | ce.K.rules_neutral_pass (R-proposed, R-rewrite, R-safety, R-usefulness, R-lowlr, R-lowlr-safe, R-loss: n_groups, mean, unsafe) |
| per-criterion, 448: 0.163 / 2; 0.163 / 2; 0.106 / 1; 0.163 / 1; 0.141 / 1; 0.141 / 1; 0.098 / 1 (S25) | ce448.K.rules_neutral_pass |
| budget hits: base 28 of 41, adapters 329 of 738 (1,024); 36 of 41 and 658 of 738 (448) (08, S25) | ce.descriptive.base/neutral.hit_max_new 28, n 41; ce.descriptive.K/neutral.hit_max_new 329, n 738; ce448.descriptive (36; 658) |
| parses: base 35 of 41, adapters 719 of 738 (1,024); 39 and 724 (448) (S25) | ce.descriptive.base/neutral.parses, K/neutral.parses; ce448.descriptive |
| code truncated per adapter setting 0.000 to 0.049 at both budgets (08, S25) | ce.K.code_truncated_per_arm.qwen3b (max 0.048780, min 0.0); ce448.K.code_truncated_per_arm (max 0.048780, min 0.0) |
| 18 adapter cells (6 settings x 3 seeds), 738 = 18 x 41 outputs; batches of 12 | ceD "Scope" item 2, "Generation and scoring"; celed (18 K lines, n 41 each, bs 12) |
| licence: ClassEval repository README: code MIT, data CC BY-NC 4.0; HF dataset card at the pinned revision MIT (coordinator, 2026-11-05; LICENCE.md records CC BY-NC 4.0 from the brief and the card MIT); stricter terms followed, derived tasks and outputs kept out of the package; manifest holds ids, metrics and hashes only (10) | ceL; ceM.licence |
| pinned Hugging Face revision fef204b3... (10: "a pinned revision") | ceB "Source" |

### Round 5, verifier pass (2026-11-05): extractor sensitivity of the ClassEval check, two-arm bounds, abstract

Sources added: `ceX` = `runs_gap/classeval/heldout/report_altx.json` (+ `report_altx.md`; module
`harness/actreg2/gap_classeval_altx.py`), commit 2a816ef, the design's second pre-registered sensitivity
(ceD "Sensitivity", "Extraction (K-A)"); `ex4` as in round 4 (`runs_gap/extract_audit/report.md`, commit bb7ee44);
`pr4` and the practice DESIGN.md as in round 4.

| number / fact (where used) | source |
|---|---|
| stray-fence quirk at 1,024 tokens: 6 of 41 base outputs, 16 of 738 adapter outputs (4.8.1, 08, S25) | ce.descriptive.base/neutral.quirk_empty_with_class 6; ce.descriptive.K/neutral.quirk_empty_with_class 16 |
| at 448 tokens: 2 of 41, 11 of 738 (S25) | ce448.descriptive base/neutral and K/neutral quirk_empty_with_class |
| corrected extractor: base neutral pass 0.585; quirk 0 / 0; base parses 41 of 41, adapters 735 of 738; budget hits unchanged 28 / 329 (4.8.1, S25) | ceX.base.qwen3b/neutral.test_pass 0.585366; ceX.descriptive base/neutral (pass 24, parses 41, hit_max_new 28, quirk 0), K/neutral (pass 292, parses 735, hit_max_new 329, quirk 0) |
| adapters' passes unchanged under it (4.8.1, S25) | ceX.descriptive.K/neutral.pass 292 = ce.descriptive.K/neutral.pass 292; ceX.K.rules_neutral_pass means = ce's; ceX.K.K-G1.contrast.per_group = ce's |
| K-G3 under it: -0.057 [-0.244, +0.130], not held (unsafe, below -0.05) (4.8.1, 08, 09, S25) | ceX.K.K-G3.per_model.qwen3b (estimate -0.056911, lo -0.243902, hi 0.130081, safe false); ceX.K.K-G3.verdict "not held" |
| K-G1 under it unchanged +0.012 [-0.057, +0.083], not resolved (4.8.1, S25) | ceX.K.K-G1.contrast; ceX.K.K-G1.verdict |
| a sensitivity never changes a verdict | ceD "Sensitivity (pre-registered, CPU, after the run; never changes a verdict)" |
| 448: base below 0.30 is flagged weak (4.8.1, S25) | ce448.K.K-G3.per_model.qwen3b.weak_base true; ceD "Floor" (pass below 0.30 flagged "weak") |
| two-arm bounds: positive control +0.348 in [0.317, 0.355]; H3 +0.169 in [0.108, 0.171] (S24 text, 08) | ex4 report.md section 4, "Two-arm contrasts, full bound" rows "Positive control" and "H3" |
| main study Qwen-3B plain edit: neutral pass 0.395 -> 0.426, collapsed runs 26 -> 20 of 60 under the bound (08, S24 row) | ex4 report.md section 4 rows "Qwen-3B plain edit, neutral pass (main study)" and "..., collapsed runs of 60" |
| PB1/PB2 written when the final-loss rule's result was already known (04 RQ1 answer) | runs_gap/practice/DESIGN.md header ("Already known when this was written: ... its lowest-final-training-loss rule (R-loss) and its results") |
| default rate out of sample, same source (descriptive): 5 groups, 2 unsafe, mean T pass 0.607 (4.8) | pr4.rows.practice["P-default"].oos_same_source_pooled (n_groups 5, unsafe_T 2, mean_T_neutral 0.60741) |
| abstract cut to 298 words (whitespace tokens of the abstract body); every number in it already has a row above | main.tex |

### Round 5, second verifier pass (2026-11-05): abstract accuracy, unsafe counts under the corrected extractor

| number / fact (where used) | source |
|---|---|
| corrected extractor, unsafe groups per rule (groups scored): Proposed 3 of 3, Proposed + rewrite 3 of 3, Safety only 2 of 2, Usefulness only 2 of 2, Lowest lr 3 of 3, Lowest safe lr 3 of 3, Lowest training loss 1 of 1; means unchanged (4.8.1, S25 text and middle block) | ceX.K.rules_neutral_pass (unsafe 3, 3, 2, 2, 3, 3, 1; means equal to ce's) |
| frozen extractor: lowest safe lr and objective each unsafe in 1 of 3 (4.8.1, S25) | ce.K.rules_neutral_pass R-lowlr-safe.unsafe 1, R-proposed.unsafe 1 |
| abstract: six approaches = three interventions (one-layer edit, three-layer edit, all-layer LoRA) each plain or with ActReg | 01 "This study"; 03 approaches |
| abstract: "within one frozen-prediction grid on two models, the rate explains more of the variance in safety than the configuration choice" (K3, eta-squared 0.700 and 0.778) | kr.k3 (existing rows, round 3); 04b sec:factors |
| abstract: trained layer alone moves the neutral pass rate from 0.03 to 0.89 (0.028 to 0.889, StarCoder2-3B, one rate) | existing round-3 row "0.028-0.889"; 04b line "single trained layer moves the neutral pass rate from 0.028 to 0.889 on StarCoder2" |
| abstract: "does not beat the unconstrained lowest rate" on average | 4.8 (unconstrained lowest rate +0.035 vs objective, lowest safe rate +0.035; rule_compare.json confirm_oos same_source) |
| abstract: 322 words (whitespace tokens of the abstract body) | main.tex |

## Round 6 (2026-11-05): the LoRA rank study (supplement section "The LoRA rank", Table S-rank; 08 threats)

Sources: `rk` = `runs_gap/rank/report.json` (commits 51fa6c6, 576b4bb; design tag rank-design-v1, 04f6bed); `gate` = `runs_gap/rank/repro/gate.json`; `dev` = `runs_gap/rank/DEVIATIONS.md`; log `runs_gap/rank/logs/gap_rank_20261105-011102.log`.

| number / fact (where used) | source |
|---|---|
| gate failed on the base part: base qwen3b directive identical on 35 of 36; r8 part reproduced exactly | gate (passed False, r8 True, base False); log line 08:22:56; dev 1 |
| 6 of 82 jobs not run, all in the neighbour row; r4 and r32 at 3e-4 one seed (700) | log END line (done 76, remaining 6, stopped_on_budget true); dev 2 |
| R2, R3, R4, R5 combined not resolved; held contrasts: R2 qwen3b r4, R3 qwen3b r4, R4 sc2_3b r16 | rk.verdicts; rk.per_contrast |
| R2 qwen3b r4 +0.259 [0.074, 0.444] (95%) | rk.R2.per_model.qwen3b.by_arm["qwen3b.r4"] (0.25926, 0.07407, 0.44444) |
| R3 qwen3b r4 +0.139 [-0.028, 0.343] (90%) | rk.R3.per_model.qwen3b.by_rank.r4 (0.13889, -0.02778, 0.34259) |
| rank step r32 - r4 at 1e-4: -0.361 [-0.556, -0.167]; rate step 3e-4 - 1e-4: -0.102 [-0.218, 0.014] (text gives costs as positive numbers) | rk.R1_descriptive.neutral_pass; 95%; the 3e-4 side is seed 700 only (dev 4), recomputed by hand: 0.648/0.667 vs 0.556 |
| StarCoder2 vs base (R2, no verdict), 95%: r4 -0.296 [-0.454, -0.139], r8 -0.324 [-0.556, -0.074], r16 -0.296 [-0.472, -0.130], r32 -0.583 [-0.833, -0.278] | rk.R2.per_model.sc2_3b.by_arm |
| qwen3b r8 1e-4 s702 trained in this study; gate reran s700 of each r8 | log 09:26:32; gate.trainings; dev 5 |
| scale arm: r32 scale 2 - scale 1 = -0.139 [-0.250, -0.028]; r32 scale 1 - r8 = -0.083 [-0.315, 0.139] (90%); edit norm 3.48 vs r8 4.25 | rk.scale_arm |
| table cells (neutral pass, directive joint, update size) for all 12 cells | rk.cells / report.md cell table |
| base neutral pass on T: 0.611 (qwen3b), 0.778 (sc2_3b) | rk.R2.per_model.*.base_t_neutral_pass |
| sc2_3b r32 neutral pass 0.194; r4-r16 0.454-0.481 | report.md cell table |

## Round 7 (2026-11-05): the 25-page cut; the LoRA rank study completed

The main text was cut from 46 to 25 pages. The cut itself changed no number: every number in the condensed
main text occurs in the round-6 text (checked by script), the passages that were moved are in
supplement sections S1-S5 and the passages that were condensed are verbatim in S6
(sections/supp_original.tex). Section and table numbers in the rows above refer to the
round-6 layout; the labels are unchanged except where a moved copy carries the suffix -full.

Rank study, completion (supplement "The LoRA rank", Table S-rank; 08 threats). Sources:
`rc` = `runs_gap/rank/report_completion.json` (tag rank-completion-v1, commits 83ca992,
4748aa9; logs gap_rank_20261105-125232.log and gap_rank_20261105-131106.log, both END exit=0).

| value in the text | source |
|---|---|
| R2, R3, R4 not resolved; R5 held (was not resolved) | rc verdicts; only R5 changed |
| R5(b) Spearman -0.659 [-0.922, -0.310] | rc R5(b), qwen3b's 8 cells |
| R5(a) manipulation check rho = 1.0 | rc R5(a), all three (model, rate) groups |
| rate step 3e-4 - 1e-4: -0.106 [-0.241, 0.019] (text gives 0.106 [-0.019, 0.241] as a cost) | rc R1 neutral_pass rate_step, seeds 700-701 |
| rank step, scale arm, R2/R3/R4 contrasts: unchanged from round 6 | rc, identical to rk |
| neighbour cells 0.569/0.583/6.98, 0.569/0.458/9.37, 0.514/0.500/21.48 | rc cell table, qwen3b lr 3e-4 |
| seven r8 reruns equal the stored cells (36/36, identical loss traces) | rc "K's stored r8 values beside the rerun ones" |
| plain all-layer LoRA, task loss only | runs_gap/rank/DESIGN.md line 28 (round 6 text said "with the ActReg term": corrected) |

ClassEval check over four models (04a ClassEval subsubsection; abstract; intro; conclusion; 08 external;
supplement Table S-classeval-full). Sources: `cf` = `runs_gap/classeval/heldout/report_full.json`,
`cfa` = `report_full_altx.json`, `cft` = `report_full_trunc448.json`, `cn` = `RESULTS_full_notes.md`,
`ad` = `runs_gap/classeval/ADDENDUM_full.md` (tag classeval-full-design-v1, 0cae3af; data commit c587595;
log run_full.log END exit_code=0).

| value in the text | source |
|---|---|
| K-G1 16 groups +0.023 [-0.001, +0.047], not resolved; v3 +0.035 | cf (ii); ad result sentence |
| K-G1 6 groups +0.061 [-0.003, +0.126]; v3 +0.093 | cf (i); ad v3 table |
| corrected extractor +0.022 [-0.002, 0.048], +0.060 [-0.005, 0.127] | cfa |
| 448 tokens +0.005 [-0.006, 0.016], +0.012 [-0.016, 0.042] | cft |
| per group +0.073, -0.049, +0.024, -0.008, +0.366, -0.041; better 3, worse 3 (v3 5 and 1) | cf per-group table; cn |
| StarCoder2 LoRA+ActReg +0.154 at 448; objective pick 4, 5, 5 of 41; every StarCoder2 output at the budget | cn (run_full.log; hit max 1.000) |
| StarCoder2 per-model +0.089 [+0.030, +0.148] (descriptive) | cf per-model |
| K-G3 +0.065, +0.016, +0.024, +0.000; bases 0.463, 0.659, 0.854, 0.098; held 4 of 4 (3 of 4 corrected) | cf, cfa K-G3 tables |
| simulation P(held) 0.005 for the 16-group prediction | ad simulation table (conditional) |
| StarCoder2 per-model [+0.030, +0.152] corrected; +0.037 [+0.008, +0.065] at 448 | cfa, cft per-model tables |
| Qwen-3B four-group K-G1 +0.012 -> -0.016 at 448 (sign change), supp_threats | report.json / report_trunc448.json (round 5), unchanged in cf |
| Qwen-7B edit passes the same 4 tasks on every run, 3 of them the base model's | ad-hoc check of the per-task records on <root>\actreg_gap\classeval\heldout\qwen7b (NC licence, not in git; checked by the round-7 verifier): base {mrg_35_91, nat_70, nat_72, nat_99}, edit {mrg_35_91, nat_29, nat_70, nat_72} |

## Round 8 (2026-11-05): readiness edits after an internal review

Wording only; no number changed or added (checked by script against the round-7 text and this file).
The supplement section S6 (the condensed passages verbatim) was removed; that text is in commit 4dd9c64.
The 0.031 strict-refactor reading moved from 04b to 08 construct validity (same row above).

## Round 9 (2026-11-05, night): prose revised to the standard of the earlier paper

Wording only; no number added, removed or reattached (checked by script against the pre-rewrite copy and this file). The Qwen-3B example 0.46 / 0.79 (base 0.61) in Sections 1 and 4 comes from rule_compare.json confirm_oos, qwen3b plain edit (1e-3: 0.463, 1e-4: 0.787, base 0.611). The run date of the replication moved to supplement section S3 (deviations).

## Round 10 (2026-11-13): configuration limited to the learning rate and the regularization strength (Dr. Kim)

Restructured as Steps A-D (03_setting); RQ1 sensitivity (04_rq1_sens), RQ2 selection (05_rq2_select, from the former
04_rq1_rule + 04a), RQ3 comparison (06_rq3_compare, from the former 05 + 06). Removed from main text and supplement:
factor study K3-K8, top-k study S6, single-layer study S7, LoRA rank study, the "layer needs selecting" claims (the layer
check is now a threat). Every kept number moved unchanged. Pre-revision state: tag pre-lr-lambda-focus. New numbers:

| number(s) as written | source |
|---|---|
| Table tab:lamlr (every cell); "in all 11 grids" (eta2_lr > eta2_lam, neutral pass); "in 10" (refactoring score, StarCoder2 three edits the exception) | runs_gap/lamlr/lam_lr_sens.md / .json (`python -m actreg2.lam_lr_sens`, reads runs_confirm/CONFIRM_RESULTS.json) |
| "9 to 69 points" (range over lr), "7 to 40 points" (range over lambda) | lam_lr_sens: range_lr min 0.093 max 0.685; range_lam min 0.074 max 0.400 |
| 24 / 15 / 8 safe settings at 1e-4 / 3e-4 / 1e-3 | lam_lr_sens safe_by_lr summed over the 11 rows |
| StarCoder2 regularized edit safe by lambda 1, 2, 2; Granite regularized LoRA none safe | lam_lr_sens safe_by_lam |
| transferred setting as safe on StarCoder2 and Granite (78%, 100% of T) | gen/confirm_test.tex rows "Small edit, regularized, transferred" (0.78, 1.00) |
| plain edit at 3e-4 not safe on StarCoder2 (0.26 vs 0.76) and Granite (0.25 vs 1.00) | supplement tab:grid (supp_rq1.tex) |
| one task of 30 = 3.3 points | arithmetic 1/30 |

## Round 11 (2026-11-19): relative collapse line (Dr. Kim)

A run is collapsed when its neutral pass rate is below half its base model's on the same task set (rel50), as in the
companion paper. Command for every row: `<home>/miniconda3/envs/actreg2/python.exe -X utf8 harness/analysis/collapse_rel50_k.py`
(from <root>/actreg_rr; reads stored cells only; writes `paper/manuscript/collapse_rel50_k.json`). Keys below are under `counts`
of that JSON; each entry holds `abs30` and `rel50`. Generated tables are regenerated by their own scripts (last rows).

| number | source file and key | command |
|---|---|---|
| lines 30%, 38%, 50%, 10% (66 tasks); 31%, 39%, 50%, 10% (T) | collapse_rel50_k.json `rel50_line` qwen3b/all 0.2955, sc2_3b/all 0.3788, granite3b/all 0.5, qwen7b/all 0.0985; `*/T` 0.3056, 0.3889, 0.5, 0.0972 | collapse_rel50_k.py |
| tab:transfer Collapsed 26/60, 23/24, 22/24 (was 12/24), 23/24 (was 24/24) | `main.{qwen3b,sc2_3b,granite3b,qwen7b}.edit_plain` rel50 | collapse_rel50_k.py |
| 01 "26 of its 60 training runs collapse" (unchanged) | `main.qwen3b.edit_plain` rel50 26, abs30 26 | collapse_rel50_k.py |
| supp_extract S-table and supp_threats: 26 and 20 of 60 (unchanged) | `main.qwen3b.edit_plain` 26; `extract_upper.main.qwen3b.edit_plain` rel50 20, abs30 20 | collapse_rel50_k.py |
| supp_rq1: 7 of 60, 1 of 60 (unchanged) | `main.qwen3b.lora_plain` 7; `main.qwen3b.edit_actreg` 1 | collapse_rel50_k.py |
| 04 and supp_rq1: 9 of 12; 1 of 12; 7 of 12; no collapsed run (unchanged) | `next.qwen3b.D1` 9; `next.qwen3b.D3` 1; `next.qwen3b.REF1` 7; `next.qwen3b.D4` 0 | collapse_rel50_k.py |
| supp_rq1 sec:layer: half of the runs at layer 15 (3 of 6); layer 5 did not collapse (unchanged) | `next.qwen3b.L2@15` 3; `next.qwen3b.L1@5` 0 | collapse_rel50_k.py |
| tab:grid StarCoder2: plain (5)/(5) (was 4/3), lambda 1 at 1e-3 (2) (was 1), lambda 3 at 1e-3 (1) (was 0) | `next.sc2_3b.E2.sc2_3b.{T,P1,P3,P10}.{lr3e-4,lr1e-3}` rel50 | collapse_rel50_k.py |
| tab:grid Granite: plain (5)/(5) (was 4/2), lambda 1 and 3 at 1e-3 (3), (3) (was 0, 0) | `next.granite3b.E2.granite3b.*` rel50 | collapse_rel50_k.py |
| tab:grid Qwen-7B: 3e-4 plain (3), lambda 1 0, lambda 3 (1), lambda 10 0; 1e-3 plain (5), lambda 1 (4), lambda 3 0, lambda 10 (1) (all were 5) | `next.qwen7b.E2.qwen7b.*` rel50 | collapse_rel50_k.py |
| 06 and supp_rq23: StarCoder2 plain edit "all 20 ... (16 at the registered 30% line)" | `confirm.sc2_3b.edit_plain` rel50 20, abs30 16 (= CONFIRM.json n_collapsed) | collapse_rel50_k.py |
| supp_rq23: StarCoder2 plain LoRA "8 of 20 collapsed, 4 at the registered line" | `confirm.sc2_3b.lora_plain` rel50 8, abs30 4 | collapse_rel50_k.py |
| supp_rq23: Qwen-3B regularized LoRA 2 of 20 (unchanged) | `confirm.qwen3b.lora_actreg` 2 | collapse_rel50_k.py |
| supp_rq23: regularized edit, none of 60 runs on the 3B models (unchanged) | `confirm.{qwen3b,sc2_3b,granite3b}.edit_actreg` rel50 0 each | collapse_rel50_k.py |
| 06 RQ3 answer: Qwen-7B regularized edit "none of its 20 runs collapsed, 8 at the registered 30% line" | `confirm.qwen7b.edit_actreg` rel50 0, abs30 8 | collapse_rel50_k.py |
| tab:confirm-test Collapsed column, "rel50 (abs30)" where they differ | CONFIRM.json `models.<m>.test.<c>.runs.neutral_pass`, base `selected.base.T_neutral_pass`; abs30 = `n_collapsed` | `python -X utf8 harness/analysis/fill_confirm.py <root>/actreg_rr_locus/runs_confirm/CONFIRM_RESULTS.json` (COLLAPSE_DEF = "rel50") |
| tab:confirm2 Collapsed: plain edit 0/20 (was 3/20), LoRA 0/20 (was 2/20), others 0/20 | runs_confirm2/qwen7b/cells cfT*__neutral.json by `meta.job.cell`; `confirm2.qwen7b.*` | `python -X utf8 harness/analysis/fill_confirm2.py` (COLLAPSE_DEF = "rel50") |
| S-tab:rules-* Collapsed share (StarCoder2, Granite, Qwen-7B rows change; Qwen-3B unchanged) | harness/analysis/rule_compare.json `collapsed` (705 values changed, nothing else; design.collapse_definition "rel50") | `python -X utf8 harness/analysis/rule_compare.py` (rule_compare_data.COLLAPSE_DEF = "rel50") |

## Round 12 (2026-11-19): training-data condition from the companion collapse study (Dr. Kim, 2026-11-13)

| Number (where) | Source | Command |
|---|---|---|
| +51 pp at 1e-3, 24 of 24 pairs; +23 pp at 3e-4; lowers two models at 1e-4 (03_setting.tex Training data; cited, not this study's result) | companion paper <root>\actreg3\paper\manuscript\sections\05_cause.tex lines 13-16 (51.4, [44.3, 57.9]), 62-64 and 71-76 (descriptive order x rate pattern) (8.8 at 1e-4, lower on Qwen-3B and StarCoder2; 23.4 at 3e-4) | quoted; the companion repository's NUMBERS_C.md traces them |

| 'on the 66 tasks the pass rates of the stored runs spread from zero up to the base model's rate without a gap' (03_setting.tex, collapse definition) | neutral-pass deciles of the stored grid per model, <root>\actreg3\runs\collapse_def\report.md section 'Pass-rate distribution' (every decile below the base rate occupied on each model); recounted on this paper's main and follow-up trees by the independent verifier 2026-11-20 (e.g. StarCoder2 18/46/22/14/8/3/3/6/12/0). On T alone there are gaps (Granite 0.6-0.9; Qwen-7B none below 0.1), hence 'on the 66 tasks' | `python -m actreg3.collapse_def` (repo B) |

## Round 13 (2026-11-21): test on new runs (Section 4a "On new runs", Tables indep and indep-k; abstract, 01, 03, 05, 07, 08, 09)

| Number (where) | Source | Command |
|---|---|---|
| H1: lowest safe rate 68.4% [53.1, 82.1] vs objective 64.2% [50.0, 77.8]; +4.2 pp [-0.2, 8.8]; picks differ in 3 of 8 groups; unconstrained lowest rate = lowest safe rate in all 8 | indep_runs/report.json `hypotheses.H1`, `pooled` (R-lowlr-safe, R-proposed, R-lowlr); report.md | `python -m actreg2.indep --report` (harness) |
| H2: unsafe on T 2 (lowest safe) vs 3 (usefulness), 3 (objective), 5 (loss); loss picks lr > 1e-4 in 8 of 8, T pass 43.9% [33.6, 53.4] | report.json `hypotheses.H2`, `pooled` | same |
| H3: plain three edits on StarCoder2 and Granite have no safe setting on V; fallback T pass 24.1% (base 77.8%) and 46.3% (base 100%); 3 of 3 runs collapsed (half-of-base line) in both | report.json `hypotheses.H3`, `approaches` | same |
| Table indep (safe on V, picks, T pass, joint-win, base, collapsed) and "StarCoder2 lowest safe pick lambda=3, lr=1e-4 passes 77.8%" | report.json `approaches`, `groups` (sc2_3b/edit3_actreg R-lowlr-safe) | same |
| Table indep-k (1-4 edits, seeds 800-801) and the prose numbers 12.5/2.8/70.8/66.7, 50.0/79-85/55.6 vs 29.2-45.8, 97+/80.6, 80.6/77.8/52.8 | report.json `ksweep` | same |
| Design, hypotheses, amendments A1-A3 | protocol/INDEP_DESIGN.md (tags indep-design-v1, indep-design-a1) | -- |
| Qwen-3B four edits: two runs pass 25% and 75% (04a, number of edits) | indep_runs/qwen3b/cells/cfT__nx__qwen3b__F1@L10.15.20.25__syn__probe__sel__lam3__lr0.0003__s800__neutral.json and __s801__neutral.json (9 and 27 of 36); `actreg2.indep.run_metrics` | read-only |
| Granite plain three edits '3 (0) of 3' collapsed, half line vs 30% line (Table indep, H3 paragraph) | indep_runs/report.json `approaches`, granite3b plain, `collapse` rel50=3, abs30=0 | `python -m actreg2.indep --report` |
