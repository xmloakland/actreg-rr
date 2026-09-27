# Pre-registered protocol — P3 confirmatory phase

**Frozen:** 2026-07-14, on branch `research/activation-engineering-agent-systems`
(the commit adding this file is the freeze point; cite its hash in the paper).
**Status:** all analyses below are CONFIRMATORY. Everything reported so far
(E1–E10) is exploratory/feasibility and is labeled as such in the manuscript.
No metric, threshold, contrast, or exclusion rule below may change after this
commit; deviations must be reported as deviations.

## 1. Primary outcome (unchanged from exploratory phase, now frozen)
- **joint-win**: behavior tests pass AND whole-design mean-LCOM4 strictly improves,
  per task, seed-averaged (3 seeds) before aggregation.
- Metric validity rules (frozen): generations that are empty, unparseable, or contain
  zero class definitions are UNSCOREABLE (excluded from cohesion aggregation, counted
  as test-fail); loop states are adopted only if non-empty + parseable + ≥1 class.
- Secondary: pass-rate, mean-LCOM4 reduction, edit similarity, parse rate.

## 2. Confirmatory hypotheses (directional, stated before data)
- **H1 (package):** ActReg+directive > base-neutral on joint-win.
- **H2 (write-alone):** ActReg+neutral > base-neutral on joint-win.
- **H3 (anchor):** ActReg+neutral > task-only+neutral AND > sham+neutral on pass-rate.
- **H4 (vs prompt):** ActReg+directive > base+directive on joint-win.
  (The exploratory estimate is +0.16, n.s. at n=30; this is the hypothesis the
  confirmatory sample size is chosen for.)
- **H5 (fire-once, fixed prompt):** with the multi-class-safe neutral prompt (§4),
  fire-once ActReg holds ≥80% of its step-1 joint-win at k=8.

## 3. Statistics (frozen)
- Paired per-task contrasts; Wilcoxon signed-rank, one-sided for H1–H5 as stated.
- Holm correction within the family {H1..H5} per model.
- Bootstrap 95% CIs (10,000 resamples) reported alongside.
- α = .05 after Holm. n per surface: exec bench ≥ 60 tasks (expand exec_bench_v2 by
  30 new tasks authored BEFORE any confirmatory generation; self-check gate identical);
  corpus: all 170 pairs, strata reported.
- Seeds: 3 training seeds; trajectory runs use all 3 (not seed-0 only).

## 4. Frozen fixes applied before confirmatory runs
- Neutral prompt reworded to be multi-class-safe:
  "# Rewrite the following Python code.\n{code}\n# Rewritten version:\n"
  ("class" → "code"; exploratory data showed the singular wording degrades
  refactored multi-class states). The directive prompt is unchanged.
- Per-model calibration allowed ONLY on dev splits disjoint from all reported
  surfaces: λ ∈ {0.3,1,3,10}, α ∈ {4,8,12,20}, τ re-fit per model; ℓ* = probe-best.
- Models: Qwen2.5-Coder-3B & 7B, StarCoder2-3B, Granite-3B (all four, no cherry-pick;
  per-model results reported individually plus a fixed-effects summary).

## 5. Exclusion / deviation rules
- A task is excluded only if the BASE model fails its behavior test on the original
  source (oracle floor violation) — decided before any arm generation.
- Runs that crash are resumed from cache, never partially reported.
- Any deviation from this document is listed in a "Deviations" subsection of the paper.
