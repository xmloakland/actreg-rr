# Compute cost of the stored evidence

Command: `python harness/analysis/cost.py` (run from `<root>\actreg_rr`)

Inputs (read-only): main: `<root>\actreg_rr\runs\ledger.jsonl` (2457 lines, kinds {"eval": 1332, "train": 912, "distinct": 213}, 0 smoke lines skipped); confirm: `<root>\actreg_rr\runs_confirm\ledger.jsonl` (2876 lines, kinds {"nx_eval": 1916, "nx_train": 954, "nx_nonfinite": 2, "cf_selected": 4}, 0 smoke lines skipped); confirm2: `<root>\actreg_rr\runs_confirm2\ledger.jsonl` (549 lines, kinds {"nx_eval": 366, "nx_train": 182, "cf2_selected": 1}, 0 smoke lines skipped); next: `<root>/actreg_rr_locus/runs_next/ledger.jsonl` (1160 lines, kinds {"nx_eval": 776, "nx_train": 384}, 0 smoke lines skipped).
GPU: NVIDIA GeForce RTX 3090 (from `<root>\actreg_rr\runs\pilot_driver_run1.out`, line 386).
GPU hours = (training seconds + evaluation seconds) / 3600 of the non-smoke training and evaluation ledger lines only; preflight checks, runs aborted with a non-finite loss (no 'sec' recorded) and anything not ledgered are not counted. Selection hours = cfV cells + the training runs they score (confirmatory trees); in the main and follow-up trees V is scored inside the 66-task cells and the selection step cannot be separated (NaN). Eval cells by task set: V = validation only, T = test only, A = all 66, dev = development cells of the main tree. Lines without a model in their key (next-tree base cells) are 'unattributed'. Duplicate keys in a ledger are counted as separate runs (see n_duplicate_keys).

| model | body | train runs | eval cells (by set) | train h | eval h | GPU h | selection h | peak VRAM GB |
|---|---|---|---|---|---|---|---|---|
| qwen3b | main | 684 | 954 {"A": 936, "dev": 18} | 11.34 | 72.22 | 83.55 | NaN | 11.7 |
| qwen7b | main | 76 | 126 {"dev": 4, "A": 122} | 0.63 | 8.04 | 8.68 | NaN | 16.6 |
| sc2_3b | main | 76 | 126 {"dev": 4, "A": 122} | 0.41 | 4.35 | 4.76 | NaN | 6.8 |
| granite3b | main | 76 | 126 {"dev": 4, "A": 122} | 0.78 | 9.22 | 9.99 | NaN | 8.6 |
| all | main | 912 | 1332 {"A": 1302, "dev": 30} | 13.16 | 93.82 | 106.98 | NaN | 16.6 |
| qwen3b | confirm | 186 | 374 {"A": 2, "V": 172, "T": 200} | 2.29 | 11.04 | 13.33 | 6.36 | 11.7 |
| sc2_3b | confirm | 266 | 534 {"A": 2, "V": 252, "T": 280} | 2.22 | 10.24 | 12.46 | 5.84 | 10.8 |
| granite3b | confirm | 237 | 476 {"A": 2, "V": 234, "T": 240} | 4.92 | 31.74 | 36.66 | 10.72 | 11.5 |
| qwen7b | confirm | 265 | 532 {"A": 2, "V": 250, "T": 280} | 3.59 | 20.51 | 24.10 | 9.75 | 22.2 |
| all | confirm | 954 | 1916 {"A": 8, "V": 908, "T": 1000} | 13.02 | 73.52 | 86.55 | 32.66 | 22.2 |
| qwen7b | confirm2 | 182 | 366 {"A": 2, "V": 204, "T": 160} | 2.74 | 12.85 | 15.59 | 6.78 | 22.2 |
| all | confirm2 | 182 | 366 {"A": 2, "V": 204, "T": 160} | 2.74 | 12.85 | 15.59 | 6.78 | 22.2 |
| unattributed | next | 0 | 2 {"A": 2} | 0.00 | 0.09 | 0.09 | NaN | 0.0 |
| qwen3b | next | 224 | 448 {"A": 448} | 3.45 | 33.36 | 36.81 | NaN | 18.5 |
| qwen7b | next | 60 | 122 {"A": 122} | 0.53 | 8.70 | 9.23 | NaN | 18.1 |
| sc2_3b | next | 60 | 122 {"A": 122} | 0.38 | 4.88 | 5.25 | NaN | 7.6 |
| granite3b | next | 40 | 82 {"A": 82} | 0.41 | 6.72 | 7.13 | NaN | 8.6 |
| all | next | 384 | 776 {"A": 776} | 4.77 | 53.75 | 58.51 | NaN | 18.5 |

Grand total GPU hours over the four ledgers: 267.63.
Outputs: `<root>\actreg_rr\harness\analysis\cost.json`, `<root>\actreg_rr\harness\analysis\cost.md`, `<root>\actreg_rr\paper\manuscript\sections\gen\cost.tex`.
