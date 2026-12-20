# What evidence does configuring code-model fine-tuning need? Manuscript and replication package

Xuemei Li and Dae-Kyoo Kim

This repository holds the manuscript and the replication package of

> **What Evidence Does Configuring Code-Model Fine-Tuning Need? Learning Rate, Executable
> Validation and Selection Rules**

The study asks how a fine-tuning configuration (the learning rate, the edited layers and any
method-specific regularization strength) can be chosen per code model from a small set of
validation tasks with executable tests, when fine-tuning a model to refactor can break the
code. Six approaches (one-layer and three-layer residual edits and all-layer LoRA, each plain
or with the activation-alignment regularizer of our earlier paper, submitted to ACM TOSEM),
four code models (Qwen2.5-Coder-3B, StarCoder2-3B, Granite-3B-Code, Qwen2.5-Coder-7B) and 66
executable refactoring tasks. It compares the pre-specified joint-win objective with eight
alternative selection rules on the same candidates, in-sample and out of sample, reports the
pre-specified comparison of the approaches under the rule in a replication written before its
runs, and separates the configurations that refactor from those that are safe because they leave
the code unchanged. The headline: the learning rate a selection criterion picks largely decides
whether it ships broken code. Out of sample, on the replication's 16 candidate groups with every
pick scored on the test tasks from the same stored selection-stage runs (240 evaluation cells),
selecting for usefulness or for the lowest training loss, or keeping the development-split
setting, picks a rate above 1e-4 in 8 of 16, 12 of 16 and 5 of 5 groups and leaves 10 of 16, 11 of
16 and 5 of 5 unsafe, against 6 of 16 for the lowest learning rate among the settings safe on the
validation tasks. The pre-specified joint-win
objective did not hold up: the lowest safe rate does as well or better (test pass 0.622 against
0.587; difference 0.035, [0.003, 0.079], 16 groups, three runs per outcome, comparison made after
the fact), and neither is better on joint-win (difference -0.013, [-0.043, 0.013]). The constraint is not shown to beat the lowest
rate taken without it on average (0.623), and its pre-stated strict test fails; what the
executable validation set adds is the report that in 4 of the 16 groups nothing in the searched
space is safe (two already escalated to three edits, two with all-layer LoRA), so none of their
settings should be shipped. A
validation set of easy tasks does not see the loss on hard tasks, and the edited layer, fixed in
advance, also needs selecting.

**Current paper:** [`paper/manuscript/main.pdf`](paper/manuscript/main.pdf) (36 pages) and
[`paper/manuscript/supplement.pdf`](paper/manuscript/supplement.pdf) (15 pages); build of
30 October 2026, venue not yet chosen (ACM template without a journal name). Every number in
the manuscript is traced to a result file in
[`paper/manuscript/NUMBERS_K.md`](paper/manuscript/NUMBERS_K.md).

## Research questions

| RQ | Question | Analysis |
|---|---|---|
| RQ1 | How can the configuration be chosen per model from validation tasks alone, and how does the proposed rule compare with alternative selection rules (eight, including the lowest safe learning rate) on the same candidates, in-sample on the stored grid and out of sample on the replication's candidates, under other validation/test splits and under near-ties? | `harness/analysis/select_config.py`, `rule_sensitivity.py`, `cost.py`, `rule_compare.py` (+ `rule_compare_data.py`, `rule_compare_rules.py`, `rule_compare_oos.py`, `rule_compare_oos_table.py`); out-of-sample scoring of the stored selection-stage adapters by `harness/score_s1b.py` (and `--settings proposed`), records in `runs_s1b/` |
| RQ2 | Under the rule, how do the six approaches compare on held-out test tasks, in a replication whose rule, seeds and tests were written before its runs? | `harness/actreg2/confirm.py`, `confirm2.py`; tables by `fill_confirm.py`, `fill_confirm2.py`, `fill_hypotheses.py` |
| RQ3 | Which selected configurations refactor, and which are safe because they leave the code unchanged? | `harness/analysis/effectiveness.py` |

The pre-registered design of the replication is frozen at the tag `design-freeze-2026-09-30`
(commit `9d7439e`); its five hypotheses are all reported, two of them not supported.

## Layout

| Path | What it is |
|---|---|
| `paper/manuscript/` | The manuscript: `main.tex`, `sections/`, `supplement.tex`, `refs.bib`, `figs/`, the number ledger `NUMBERS_K.md`, and the built PDFs. |
| `harness/` | The experimental harness, Python package `actreg2`: training of the activation edits and LoRA, the alignment term and its gate, scoring on the benchmark, and the pre-specified analysis of the main study (`actreg2/analysis.py`). See `harness/README.md` for the runbook. |
| `harness/analysis/` | CPU-only analysis scripts that read the stored per-task records: the selection rule, its sensitivity and cost, and its comparison with alternative rules (RQ1), the tables and hypothesis table of the replication (RQ2), the effectiveness analysis (RQ3); each writes a `.md` and a `.json` next to itself. |
| `harness/actreg2/confirm.py`, `confirm2.py` | The pre-specified replication and its second round on Qwen2.5-Coder-7B; `nextexp.py` is the exploratory follow-up queue, whose output is not part of the paper. |
| `runs_confirm/`, `runs_confirm2/` | Every run record of the replication and of its second round: per-cell JSON with the generation, the test outcome and the scores of each task, and the aggregated `CONFIRM_RESULTS.json`. |
| `harness/frozen/design.json` | The frozen design of the main study (hypotheses, sample size, seeds, resolved decoding parameters). |
| `harness/assets/` | The inherited materials, each with the commit and SHA-256 of its source recorded in `PROVENANCE.json`: the 66-task benchmark and its validity self-check, the 90-pair training corpus, the 24-pair development split, the frozen probe and scaler of each model (`probes/`), and the LCOM4 implementation. |
| `protocol/` | The confirmatory protocol announced in the earlier paper and its amendment. |
| `stage1/` | The plan of the study and the planning statistics the pilot's report uses. |

## Paths in logs and scripts

Absolute paths of the machine the runs were made on are written as placeholders: `<root>` is the drive or folder holding the working directories (for example `<root>/actreg_rr` is this repository and `<root>/actreg_gap` the folder of the follow-up runs), and `<home>` is the user's home folder. Set them to your own locations before re-running a script that names one. No value in any result file was changed.

## Reproducing the analyses

The analyses need only a CPU and the stored per-task records. Everything is on the single
branch `main`.

```bash
pip install -r harness/requirements.txt
python -m pytest -q harness/tests            # 84 tests, a few minutes
cd harness && python -m actreg2.analysis     # main study: writes runs/RESULTS.md and RESULTS.json
python harness/analysis/select_config.py      # RQ1: the rule on the stored runs
python harness/analysis/rule_sensitivity.py   # RQ1: sensitivity to the margin and the validation set
python harness/analysis/cost.py               # RQ1: GPU-hours per model
python -X utf8 harness/analysis/rule_compare.py  # RQ1: the proposed rule against alternative rules on the stored candidates, the split sensitivity and the tie analysis
python harness/analysis/fill_confirm.py       # RQ2: tables of the replication
python harness/analysis/fill_confirm2.py      # RQ2: tables of its second round
python harness/analysis/fill_hypotheses.py    # RQ2: the pre-registered hypothesis table
python harness/analysis/effectiveness.py      # RQ3: effectiveness of the selected settings
```

Training and generation ran on one NVIDIA RTX 3090 with PyTorch 2.6.0, `transformers` 5.5.4
and `peft` 0.19.1. Every run writes its own record; nothing is overwritten. Trained adapters
and the per-generation records of the main study will be deposited in an archival repository
with a DOI on acceptance.

## Building the paper

```bash
cd paper/manuscript
pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex supplement && bibtex supplement && pdflatex supplement && pdflatex supplement
```

The build uses `acmart` with the `nonacm` option until a venue is chosen.
