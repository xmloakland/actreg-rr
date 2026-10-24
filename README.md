# Configuring activation-regularized fine-tuning per model: manuscript and replication package

Xuemei Li and Dae-Kyoo Kim

This repository holds the manuscript and the replication package of

> **Configuring Activation-Regularized Fine-Tuning per Model: A Test-Free Selection Rule and
> Its Confirmatory Evaluation on Four Code Models**

The study extends our earlier paper on activation-regularized fine-tuning (ActReg),
submitted to ACM TOSEM, from one model and one setting to four code models
(Qwen2.5-Coder-3B, StarCoder2-3B, Granite-3B-Code, Qwen2.5-Coder-7B) and 66 executable
refactoring tasks. It asks how the learning rate, the alignment strength and the edited
layers can be chosen per model without the held-out test tasks, whether the edit trained with
the term then beats the plain edit, LoRA and the prompt alone in a replication written before
its runs, and what the configured model is worth as a refactoring tool.

**Current paper:** [`paper/manuscript/main.pdf`](paper/manuscript/main.pdf) (28 pages) and
[`paper/manuscript/supplement.pdf`](paper/manuscript/supplement.pdf) (8 pages); build of
24 October 2026, venue not yet chosen (ACM template without a journal name). Every number in
the manuscript is traced to a result file in
[`paper/manuscript/NUMBERS_K.md`](paper/manuscript/NUMBERS_K.md).

## Research questions

| RQ | Question | Analysis |
|---|---|---|
| RQ1 | How can the learning rate, the alignment strength and the edited layers be chosen per model from validation tasks alone, and what does the rule cost? | `harness/analysis/select_config.py`, `rule_sensitivity.py`, `cost.py` |
| RQ2 | Under the rule, does the small edit with ActReg pass more test tasks than the plain edit, LoRA and the base model, in a replication whose rule, seeds and tests were written before its runs? | `harness/actreg2/confirm.py`, `confirm2.py`; tables by `fill_confirm.py`, `fill_confirm2.py`, `fill_hypotheses.py` |
| RQ3 | What is the configured model worth: does it refactor, or is it safe because it leaves the code unchanged? | `harness/analysis/effectiveness.py` |

The pre-registered design of the replication is frozen at the tag `design-freeze-2026-09-30`
(commit `9d7439e`); its five hypotheses are all reported, two of them not supported.

## Layout

| Path | What it is |
|---|---|
| `paper/manuscript/` | The manuscript: `main.tex`, `sections/`, `supplement.tex`, `refs.bib`, `figs/`, the number ledger `NUMBERS_K.md`, and the built PDFs. |
| `harness/` | The experimental harness, Python package `actreg2`: training of the activation edits and LoRA, the alignment term and its gate, scoring on the benchmark, and the pre-specified analysis of the main study (`actreg2/analysis.py`). See `harness/README.md` for the runbook. |
| `harness/analysis/` | CPU-only analysis scripts that read the stored per-task records: the selection rule and its sensitivity and cost (RQ1), the tables and hypothesis table of the replication (RQ2), the effectiveness analysis (RQ3); each writes a `.md` and a `.json` next to itself. |
| `harness/actreg2/confirm.py`, `confirm2.py` | The confirmatory replication and its second round on Qwen2.5-Coder-7B; `nextexp.py` is the exploratory follow-up queue, whose output is not part of the paper. |
| `runs_confirm/`, `runs_confirm2/` | Every run record of the replication and of its second round: per-cell JSON with the generation, the test outcome and the scores of each task, and the aggregated `CONFIRM_RESULTS.json`. |
| `harness/frozen/design.json` | The frozen design of the main study (hypotheses, sample size, seeds, resolved decoding parameters). |
| `harness/assets/` | The inherited materials, each with the commit and SHA-256 of its source recorded in `PROVENANCE.json`: the 66-task benchmark and its validity self-check, the 90-pair training corpus, the 24-pair development split, the frozen probe and scaler of each model (`probes/`), and the LCOM4 implementation. |
| `protocol/` | The confirmatory protocol announced in the earlier paper and its amendment. |
| `stage1/` | The plan of the study and the planning statistics the pilot's report uses. |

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
