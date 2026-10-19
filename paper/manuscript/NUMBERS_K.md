# NUMBERS_K.md: sources of the numbers in the rewritten text of Paper K

Working file (2026-10-18, revised after the verifier's pass). Lists every number that
appears in text written or substantially rewritten for the configuration paper, and
every number that was moved from a table that no longer exists into prose. Paragraphs
moved verbatim from paper 2's manuscript (sec:p1, the relation table, the
primary/secondary result paragraphs of the replication, the round-2 paragraphs, the
protocol, the tables written inline) keep their numbers and their original sources
(runs/RESULTS.md and runs/RESULTS.json, runs_next/NEXT_RESULTS.md under
D:\actreg_rr_locus, harness/analysis/select_config.json, runs_confirm/CONFIRM_RESULTS.json,
runs_confirm2/CONFIRM2_RESULTS.json), as recorded in the header of main.tex.

Abbreviations: `gen/X` = paper/manuscript/sections/gen/X.tex (generated bodies);
`eff.md` = harness/analysis/effectiveness.md; `sens.md` =
harness/analysis/rule_sensitivity.md; `cost.md` = harness/analysis/cost.md;
`select.json` = harness/analysis/select_config.json; `RESULTS.json` =
runs/RESULTS.json; `NEXT.md` = D:\actreg_rr_locus\runs_next\NEXT_RESULTS.md;
`ledger` = runs_confirm/ledger.jsonl; `RESULTS3` = D:\actreg3\RESULTS.md; `profile` =
D:\actreg3\runs\profile.md; `HEAD:<file>` = paper 2's manuscript at commit 756c142
(used only where the number is an inline table cell of that manuscript and the
underlying file is named next to it).

## Abstract and introduction (01)

| number | source |
|---|---|
| +0.02 to +0.09 (inherited rule, protection) | tab:transfer rows (moved; RESULTS.json secondary block, actreg minus plain per model: +0.08, +0.09, +0.02) |
| 0.40, 0.59, 26 of 60, 0.74, 1 run, +0.35 [0.27, 0.42], 57 of 60 | RESULTS.json `checks.1_positive_control` (mean 0.3480, ci95 [0.2749, 0.4211], n_pos 57, n 60); cell means and collapsed counts in runs/RESULTS.md main-study table (plain 0.40 / 26 collapsed, ActReg 0.74 / 1 collapsed, base 0.59) |
| within 0.03 (LoRA vs base) | runs/RESULTS.md: plain LoRA 0.56 vs base 0.59 (LoRA collapse check, failed) |
| 30 validation tasks, 36 test tasks, 66 tasks | select_config.py N_VAL = 30; benchmark file (66 tasks) |
| 5.8 to 10.7 GPU-hours (selection) | cost.md selection h: 6.36, 5.84, 10.72, 9.75 (gen/cost Confirmatory rows) |
| 0.01 (two safe candidates on Qwen-3B) | select.json qwen3b pick "edit actreg": V_directive of the two candidates 0.69 vs 0.68 (tab:select caption) |
| +0.22 to +0.56, +0.09 to +0.51 | gen/confirm_primary rows (a)/(b) for the three 3B models |
| +0.29, +0.16 (round 2) | gen/confirm2_contrasts rows (a), (b) |
| +0.21 (Qwen-3B gain over prompt), intervals over runs and tasks | eff.md qwen3b edit_actreg +0.210 [+0.192, +0.228] runs, +0.210 [+0.008, +0.412] tasks |
| 89%, 97% (unchanged shares) | gen/effectiveness_main "Same" column (eff.md same_neutral 0.890, 0.969) |
| +0.08 (Granite, over runs; interval over tasks includes zero), -0.01 (StarCoder2) | eff.md granite3b edit_actreg +0.079 [+0.069, +0.089] runs, [-0.039, +0.197] tasks; sc2_3b edit_actreg -0.007 |
| -0.05 (Qwen-7B, three edits, round 2) | eff.md qwen7b@2 edit_actreg -0.046 [-0.055, -0.037] |
| 20 new runs, eight tests, 30 validation tasks | runs_confirm design (confirm.py), as in sec:confirm-design |

## Setting (03), new or rewritten sentences only

| number | source |
|---|---|
| 0.56 vs 0.59 (plain LoRA vs base, main study) | runs/RESULTS.md LoRA collapse check |
| +0.17 (H3), 0.06 (H5), ±0.10, 0.15 (collapse check) | runs/RESULTS.md hypothesis table (H3 supported +0.17; H5 TOST not shown within ±0.10, LoRA − edit 0.06) |
| 267.6 GPU-hours (four ledgers) | cost.md "Grand total GPU hours over the four ledgers: 267.63" |
| δ = 0.05 | sec:rule step 4 (select_config.py DELTA) |
| follow-up blocks folded from the removed tab:design: seeds 200--211, 200--205, 300--304; 12, 6, 5 runs; layers 5, 15, 25, 35; λ ∈ {0,1,3,10}; lr ∈ {3e-4, 1e-3}; 72% depth; three edits | HEAD:03_setting.tex tab:design rows (NEXT.md cell list: REF1/L1/L2 12 and 6 runs; E2.* 5 runs; E3d/E3m 5 runs) |
| prompts quoted in prose (training, neutral, directive wording) | HEAD:03_setting.tex tab:prompts (benchmark file and harness prompt constants) |

## RQ1 (04): sensitivity and cost subsections (new); numbers moved into prose from removed tables

| number | source |
|---|---|
| 23 of 24, 24 of 24, 12 of 24, 26 of 60 | tab:transfer (RESULTS.json secondary block collapsed counts) |
| 0.88, 0.23, 0.29 (development split, StarCoder2); zero at every λ (Qwen-7B) | runs/dev cells (RESULTS.md development-split table), as in HEAD:05_rq2 sec:inherited |
| 0.26, 0.09, 0.25 vs 0.76, 0.20, 1.00 | tab:grid plain column at 3e-4; tab:models base column |
| moved from the removed tab:lr: LoRA plain 3e-4: 0.56, 7/60, 0.61; LoRA plain 1e-3: 0.21, 9/12; small edit plain 1e-3: 0.38, 7/12; 3e-4: 0.64, 1/12; ActReg 1e-3: 0.74, 1/60, 0.56; ActReg 3e-4: 0.82, 0/12, 0.56 | HEAD:04_rq1.tex tab:lr rows (runs/RESULTS.md main-study table for the 60-run rows; NEXT.md D-block for the 12-run rows) |
| -0.35 [-0.51, -0.19]; +0.26 [0.04, 0.47]; +0.19 [0.06, 0.31]; +0.08 [0.05, 0.12]; -0.06 [-0.25, 0.13]; -0.03 [-0.27, 0.20] | NEXT.md contrasts (learning-rate swap), as in HEAD:04_rq1 sec:lr |
| moved from the removed tab:multi: Qwen-7B three edits 0.51 / 0.72 (plain), 0.48 (ActReg), one edit 0.02; Qwen-3B three edits ActReg 0.37 vs one edit 0.75; StarCoder2 0.36 vs 0.55; layers 13,19,25 / 15,20,25 / 15,21,25; +0.49 [0.18, 0.81]; -0.03 [-0.21, 0.16] | NEXT.md rows 65--70 (E3m.qwen7b.T 0.512 / 0.724; E3m.qwen7b.P3 0.485; E3m.qwen3b.P3 0.370; E3m.sc2_3b.P3 0.361; paired references E3r/E2 0.752, 0.545) and its contrast table (E3m.qwen3b.P3 − E3m.qwen3b.T etc.); HEAD:05_rq2.tex tab:multi |
| layer experiment: +0.18 [0.04, 0.31], -0.09, -0.32; 0.68, 0.62, 0.57, 0.51; 0.61; 0.16, 0.55 → 0.17 | NEXT.md L-block contrasts and E3d cells, as in HEAD:05_rq2 sec:layer |
| 64 settings, 1,194 training runs; 50 subsets; sizes 10, 15, 20, 25; δ ∈ {0, 0.025, 0.05, 0.1} | sens.md header and tables |
| "same" for every δ and for objective "directive pass" | gen/rule_sensitivity δ and objective rows |
| 74% to 100% (StarCoder2, Granite; edit + ActReg); 0.81, 1.00 | sens.md Size-of-V table: sc2_3b 0.74/0.94/0.98/1.00; granite3b 0.98/0.98/1.00/0.98; medians 0.81, 1.00 |
| 46% to 64% (Qwen-3B edit + ActReg); 0.73 vs 0.86; base 0.61 | sens.md qwen3b 0.52/0.56/0.46/0.64; median 0.73 at |V|=20, p10--p90 0.73--0.86; base T pass select.json qwen3b base T_pass 0.611 |
| 20% to 56% (Qwen-7B one-edit ActReg fallback); three-edit setting on every subset | sens.md qwen7b 0.22/0.20/0.34/0.56; "3 edits" columns 1.00 |
| 48% to 62% (Granite plain fallback), 0.18 and 0.22 | sens.md granite3b plain 0.56/0.62/0.48/0.58; medians 0.18/0.18/0.22/0.18 |
| 0.73 to 0.86, 0.77 to 0.81, 1.00 (p10--p90 over subsets) | sens.md Size-of-V table brackets |
| 24 settings × 3 seeds; three-edit grid on StarCoder2, Granite, Qwen-7B for both edits: 3 plain and 9 ActReg settings, three seeds each; entered into the selection only for the plain edit | ledger (runs_confirm/ledger.jsonl): nx_train keys with a three-layer locus and seeds 400--402: 27 probe + 9 task runs on each of sc2_3b, granite3b, qwen7b, none on qwen3b; gen/confirm_select Safe/tried (plain 0/6, 0/6, 3/6; ActReg 5/9, 4/9, 1/9) |
| 6.4, 5.8, 10.7, 9.7 GPU-hours (selection); 6.8 (round 2) | cost.md selection h 6.36, 5.84, 10.72, 9.75, 6.78 |
| 8 plain, 24 ActReg, 2 LoRA settings (round 2) | runs_confirm2 DESIGN2.json (sec:confirm-round2 text) |
| 13.0 of 86.6 GPU-hours training, 73.5 evaluation | cost.md row all/confirm: 13.02, 73.52, 86.55 |
| 0.46 vs 0.61, 0.41 vs 0.78 | select.json qwen3b LoRA plain T_pass / base T_pass; gen/confirm_test StarCoder2 LoRA plain 0.41, base 0.78 |
| 2/2, 2/7, 1/6, 0/6, 1/1; 0.69 vs 0.68; 5 to 83 runs | select.json n_safe/n_settings per model and approach; V_directive of the Qwen-3B candidates |

## RQ2 (05): rewritten connective text and the design table folded into prose

| number | source |
|---|---|
| exploratory evaluation numbers (0.86/0.61, +0.25 [0.21, 0.28], 0.81/0.78, 1.00/1.00, 0.45/0.19, +0.26 [0.12, 0.39], 29 of 36, 36 of 36, +0.20, +0.63, +0.82 with intervals, 0.45/0.44 +0.01, 0.69/0.57, 0.46/0.61 -0.15, 0.49/0.45 -0.12, 0.87/0.52, 0.65/0.56, +0.12, +0.15, -0.01, +0.02, -0.02) | select.json per model/approach T_neutral, T_directive and contrasts; HEAD:06_rq3.tex (moved) |
| design folded from the removed tab:confirm (grid, 24 settings, seeds 400--402, 500--519, layers of the three edits, tests (a)/(b), Holm over eight, secondary list, -0.05 bound, 0.30 collapse, 85.5 / 82.8 GPU-hours) | harness/actreg2/confirm.py and runs_confirm/CONFIRM_RESULTS.json; HEAD:07_confirmatory.tex tab:confirm |
| 894 runs, 1,796 evaluations; 82.8; 13.3, 11.8, 36.7, 21.0; 85.5; 180 modules, 11.9M; 60 runs, 120 evaluations, 3.8 GPU-hours; 182 runs, 366 evaluations, 15.6 GPU-hours | runs_confirm/CONFIRM_RESULTS.md and ledgers, as in HEAD:07_confirmatory |
| layer-check numbers in prose (0.91, 0.43, 0.10; 0.74--0.83, 0.64--0.67; 1.00, 0.74 vs 0.57; 0.20, 0.62, 0.58, 0.92) | gen/confirm_layer.tex (table no longer included; body still generated by fill_confirm.py) |
| additions in prose (0.78 both, +0.00 [-0.01, +0.01]; 0.61 vs 0.66, +0.05 [+0.04, +0.07]; +0.03 [+0.01, +0.04], +0.08; 0.71 vs 0.70, +0.01 [-0.01, +0.02]; +0.18 [+0.15, +0.21]; 0.54, +0.00 [-0.01, +0.02]; 0.66, +0.05 [+0.01, +0.08]; 0.58, -0.04 [-0.05, -0.03]) | gen/confirm_supplement.tex (table no longer included) and runs_confirm/CONFIRM_RESULTS.json supplementary contrasts |
| 79%, 93%, 89%, 97% (sham / ActReg unchanged shares) | gen/effectiveness_main "Same" column |
| +0.01, +0.01 (StarCoder2 ActReg minus sham) | gen/confirm_secondary StarCoder2 column |
| 0.60 vs 0.66 (V joint-win, transferred vs selected on StarCoder2) | runs_confirm selection file sc2_3b (V_directive at lr 1e-4 vs 3e-4, λ=10) |

## RQ3 (06), all new text

| number | source |
|---|---|
| 20 seeds, 36 tasks; 6 easy, 15 medium, 15 hard | eff.md header; benchmark file difficulty labels |
| Qwen-3B ActReg +0.21 [+0.19, +0.23] runs; +0.21 [+0.01, +0.41] tasks | eff.md qwen3b edit_actreg |
| Granite ActReg +0.08 [+0.07, +0.09] runs; +0.08 [-0.04, +0.20] tasks | eff.md granite3b edit_actreg |
| StarCoder2 ActReg -0.01 [-0.03, +0.01]; transferred +0.08 [+0.07, +0.08] runs, [-0.02, +0.17] tasks | eff.md sc2_3b edit_actreg, edit_transferred |
| Qwen-7B one edit +0.00 [-0.01, +0.02]; three edits round 1 -0.04 [-0.05, -0.03]; round 2 -0.05 [-0.05, -0.04] runs, [-0.20, +0.11] tasks | eff.md qwen7b edit_actreg, supp.edit3_actreg, qwen7b@2 edit_actreg |
| LoRA plain Qwen-3B +0.23 [+0.21, +0.25] runs; +0.23 [+0.03, +0.42] tasks; 0.82 vs 0.91 | eff.md qwen3b lora_plain; gen/confirm_test |
| 0.49 vs 0.45, 0.46 vs 0.86 (exploratory) | select.json qwen3b LoRA plain / edit ActReg T_directive, T_neutral |
| 0.14 to 0.32; 0.04 to 0.05 | gen/confirm_secondary directive joint-win rows |
| median 1.50; 1.00; 1.33; 77% to 100% | gen/effectiveness_main Reduction columns |
| Granite 2.27 [1.64, 2.73]; 2.12 [1.50, 2.67]; 1.50 | gen/effectiveness_main Granite rows |
| Qwen-3B same 0%; similarity 0.62 vs 0.76; pass 0.91 | gen/effectiveness_main Qwen-3B rows; gen/confirm_test |
| 89%, 97%; 0.74, 0.99 vs 0.73, 1.00; sham 79%, 93% | gen/effectiveness_main StarCoder2 / Granite rows |
| Qwen-7B 29%, 61%; 0%; 0.70 and 0.71 | gen/effectiveness_main Qwen-7B rows; gen/confirm_supplement |
| 0.29 to 0.68 (directive similarity, selected edits); Granite 0.65 vs 0.66; 0.80 vs 0.72 | gen/effectiveness_main similarity column; eff.md granite3b pass column |
| difficulty: 0.33→0.89, 0.47→0.91, 0.20→0.04; LoRA 0.91, 0.89, 0.09; 0.00 to 0.09 (Same ≤ 4%); 0.20 to 0.80 (base); 0.53, 0.78 vs 0.53, 0.80; 0.20 | gen/effectiveness_difficulty rows |
| LCOM4 4, ten or eleven methods; two or three clusters, four or six methods | benchmark file labels; training corpus description (sec:data-bench) |

## Discussion (07): RQ4 subsection and decision procedure

| number | source |
|---|---|
| two of seven, one of six, two of two; nine of nine | select.json n_safe/n_settings; gen/confirm_select Qwen-3B ActReg 9/9 |
| λ = 3, lr = 1e-3 (inherited); λ = 10 at 3e-4 (stored runs, StarCoder2 and Granite); replication: λ = 10 at 3e-4 (StarCoder2), λ = 3 at 1e-4 (Granite), λ = 10 at 1e-4 (Qwen-3B) | select.json picks; gen/confirm_select |
| protection on V at 1e-4: 0.48, 0.63, 0.10, 0.09; at 1e-3: 0.13, 0.16, 0.31 | profile: protection_lr1e-4 0.4815, 0.6296, 0.1037, 0.08889; protection_lr1e-3 0.1253, 0.1569, 0.3132 |
| 0.64 at 3e-4 (plain edit on Qwen-3B) | HEAD:04_rq1 tab:lr row (NEXT.md D-block) |
| norm ratio at 1e-4: 0.29, 0.59, 0.88, 0.72; at 1e-3: 0.85, 0.95, 1.00, 0.96 | RESULTS3 section 2, H1 restraint table |
| +0.35 (Qwen-3B protection at 1e-3) | RESULTS.json positive control |
| 0.35 to 0.72 (out_share_u, ActReg); 0.005 to 0.020 (plain) | RESULTS3 section 2, H2 guidance table |
| +27, +0.6 (probe-score shift) | RESULTS3 section 3 table (ActReg lam 3 +27.0; plain edit +0.6) |
| 3, 11, 5, 17 (layers after the probe layer) | profile: layers_after |
| operator norm about 0.8; sham 19 of 20 | RESULTS3 section 2, H3 paragraph |
| 0.59, 0.76, 1.00, 0.20 (base neutral pass); 0.95 and 0.15 thresholds | tab:models; profile base_neutral_pass_main; sec:confirm-res-select |
| p0 on V: 0.57, 0.73, 1.00, 0.20; 72 runs per model; 0.88 / 0.23 | select.json base V_pass; confirm.py grid (24 × 3); RESULTS.md development split |
| +0.29 against -0.38 | gen/confirm2_contrasts (a); gen/confirm_primary Qwen-7B (a) |
| +0.21, +0.08, -0.01, -0.05; +0.23 against +0.21; 0.82 against 0.91 | gen/confirm_secondary; gen/effectiveness_main; gen/confirm_test |
| 79% (sham share of protection at the inherited setting) | runs/RESULTS.md main-study table: sham protection +0.28 of +0.35 (HEAD:04_rq1 "The sham recovers most of the protection") |
| 0.61 against 0.55 (plain LoRA vs plain edit directive joint-win, main study) | runs/RESULTS.md main-study table |

## Threats (08) and conclusion (09)

All numbers repeat those above or in the moved paragraphs (0.30 threshold, 448 tokens,
1.1 repetition penalty, 36 / 30 task counts, 0.69 vs 0.68, 5 to 77 runs, 20 seeds, eight
tests, 0.05 margin, one and a half tasks, 200 steps); sources as in paper 2's
09_threats.tex and the tables above.

## \PCELL placeholders

None. Every number in the rewritten text was read from a results file or an existing
generated table; no placeholder was needed.

## Tables removed in this revision (their numbers kept in prose, sources above)

tab:lr (learning-rate swap, 04), tab:multi (one vs three edits, 04), tab:prompts (03),
tab:design (03), tab:confirm (05 design), tab:confirm-layer and tab:confirm-supp (05;
their generated bodies gen/confirm_layer.tex and gen/confirm_supplement.tex are still
written by fill_confirm.py and are no longer included).

## Numbers deliberately not used

- `profile` rel_depth (0.6944, 0.8333, 0.4688, 0.8929) counts the probe layer's
  zero-based index over the number of layers, a convention that differs from
  Table tab:models (72%, 87%, 50%, 93%); only `layers_after` is cited, with its
  definition stated in the text.
- RESULTS3 sections 6 and 7 (norm/KL controls, drift prediction) are marked pending
  there and are cited only as "not complete at the time of writing".
