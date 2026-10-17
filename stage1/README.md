# stage1/: design of the paper-2 study

- `PAPER2_PLAN.md`: the plan of the study (design, hypotheses, sample size, compute,
  pilot, outline). The harness in `../harness/` implements it; see `../harness/README.md`.
- `manuscript/motivation.tex`: an early draft of the Introduction's motivation paragraph.
- `analysis/power.py`: the planning statistics used by the pilot's report (seed-as-unit
  contrasts, noncentral-t power, TOST and Fisher planning). It is imported by
  `harness/actreg2/pilot.py`.
- `data/gate_sweep_runs.csv` and `analysis/results/power.json`: the two inputs of the
  sample-size rule besides the pilot runs, taken from the earlier study's archive: the
  per-run values of its gate sweep on Qwen2.5-Coder-3B (the pilot's variance estimate is
  pooled with the same contrast there) and its pooled directive-prompt variance (used for
  H3 and H5, which the pilot does not re-estimate).

The sample-size rule is stated in the paper (Section 3, "Tests and sample size") and was
fixed before the pilot; the resulting design is frozen in `../harness/frozen/design.json`.
