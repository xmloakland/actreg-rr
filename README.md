# ActReg on four code models: manuscript and replication package

Xuemei Li and Dae-Kyoo Kim

This repository holds the manuscript and the replication package of

> **What Breaks Refactored Code, and How to Configure Fine-Tuning per Model:
> An Empirical Study of Activation-Regularized Fine-Tuning on Four Code Models**

The study extends our earlier paper on activation-regularized fine-tuning (ActReg),
submitted to ACM TOSEM, from one model and one setting to four code models
(Qwen2.5-Coder-3B, StarCoder2-3B, Granite-3B-Code, Qwen2.5-Coder-7B) and 66
executable refactoring tasks. It asks when fine-tuning a code model to refactor for
cohesion breaks the code, and how the fine-tuning must be configured per model so that
it does not.

**Current paper:** [`paper/manuscript/main.pdf`](paper/manuscript/main.pdf) (build of
17 October 2026, 49 pages, venue not yet chosen; ACM template without a journal name).

## Layout

| Path | What it is |
|---|---|
| `paper/manuscript/` | The manuscript: `main.tex`, `sections/`, `refs.bib`, `figs/`, generated tables in `sections/gen/`. |
| `paper/analysis/` | CPU-only analysis scripts that read the stored per-task records: `select_config.py` (validation/test analysis, Section 6 of the paper), `fill_confirm.py` and `fill_confirm2.py` (tables of the confirmatory replication), `fig_confirm.py` (its figure). |
| `paper/archive/` | Superseded drafts, kept for the record: the Stage-1 registered-report draft (27 September 2026), the pre-specified design text of the main study as frozen on 30 September 2026 before data collection, and an earlier article-class draft of the manuscript (9 October 2026). |
| `harness/` | The experimental harness, Python package `actreg2`: training of the activation edits and LoRA, the alignment term and its gate, scoring on the benchmark, and the pre-specified analysis (`actreg2/analysis.py`). See `harness/README.md` for the runbook. |
| `harness/frozen/design.json` | The frozen design of the main study (hypotheses, sample size, seeds, resolved decoding parameters). |
| `harness/assets/` | The inherited materials, each with the commit and SHA-256 of its source recorded in `PROVENANCE.json`: the 66-task benchmark and its validity self-check, the 90-pair training corpus, the 24-pair development split, the frozen probe and scaler of each model (`probes/`), and the LCOM4 implementation. |
| `protocol/` | The confirmatory protocol announced in the earlier paper and its amendment. |
| `stage1/` | The plan of the study and the planning statistics the pilot's report uses. |
| `STATUS.md`, `HANDOFF.md` | Dated working notes from the setup of the study (September 2026). Historical. |

## Branches

- `main`: manuscript, analysis scripts, harness, frozen design, assets.
- `exp/locus`: the confirmatory replication module (`harness/actreg2/confirm.py`, its
  second round `confirm2.py`) and every run record of the replication
  (`runs_confirm/`, `runs_confirm2/`), as well as the follow-up experiments
  (`runs_next/`). These will be merged into `main` for the final package.

## Reproducing the analyses

The analyses need only a CPU and the stored per-task records.

```bash
pip install -r harness/requirements.txt
python -m pytest -q harness/tests          # about 40 tests, about a minute
cd harness && python -m actreg2.analysis   # main study: writes runs/RESULTS.md and RESULTS.json
python paper/analysis/select_config.py    # validation/test analysis
python paper/analysis/fill_confirm.py     # tables of the replication
python paper/analysis/fill_confirm2.py    # tables of its second round
```

Training and generation ran on one NVIDIA RTX 3090 with PyTorch 2.6.0,
`transformers` 5.5.4 and `peft` 0.19.1. Every run writes its own record; nothing is
overwritten. Trained adapters and per-generation records will be deposited in an
archival repository with a DOI on acceptance.

## Building the paper

```bash
cd paper/manuscript
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The build uses `acmart` with the `nonacm` option until a venue is chosen.
