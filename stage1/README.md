# stage1/: evidence for the paper-2 Stage-1 design

See `../STATUS.md` for overall state, `../harness/README.md` for the runbook and
`../paper2/main.tex` for the manuscript.

- `PAPER2_PLAN.md`: the Stage-1 plan (design, hypotheses, n, compute, pilot, outline,
  timeline). Start here.
- `manuscript/motivation.tex`: the Introduction paragraph and contribution statement
  for the paper-2 manuscript, in the advisor's register.
- `FUTURE_WORK_FROM_PAPER1.md`: everything paper 1 defers, sorted into fix-in-paper-1,
  fold-into-paper-2, a separate online-confirmation study, and later papers.
- `DESIGN_DECISION.md`: the decision paper 2 is blocked on, with the recommendation and
  the evidence behind the plan.
- `analysis/extract.py`: builds `data/p1_cells.csv` (per model/arm/prompt/seed/task) and
  `data/gate_sweep_runs.csv` from a checkout of `xmloakland/actreg` (set `ACTREG_DIR`,
  default `/home/user/actreg`). It records input hashes in `data/p1_cells.manifest.json`.
- `analysis/power.py`: seed-as-unit contrasts, noncentral-t power, TOST and Fisher
  planning, collapse and preservation rates, and the gate × direction DiD.
- `analysis/run_power.py`: writes `analysis/results/{power.json,POWER.md}`.
- `analysis/test_power.py`: checks that the extraction reproduces paper 1's published
  numbers and that the power code agrees with simulation.

```
pip install numpy scipy pandas pytest
cd stage1/analysis
python extract.py && python run_power.py && python -m pytest -q
```

Only CPU is needed. No model is loaded.
