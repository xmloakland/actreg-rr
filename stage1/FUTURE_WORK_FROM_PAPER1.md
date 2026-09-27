# What paper 1 hands forward

Source: `xmloakland/actreg` @ `c051ab1`, `paper/main.tex` §§ Study 2–4, Discussion,
Threats, and Conclusion (about lines 700–1090), plus the reports those sections cite.
Each item is sorted by where it belongs: paper 2 (this Stage-1 registered report),
a later paper, or a fix to paper 1 itself.

## A. Fix in paper 1 before it goes out

1. **Stale claim hierarchy (main.tex around line 993).** "Limitations of the positive
   result" first gives +0.12, p = .004, 7/8. The next sentence then calls write + prompt
   vs. prompt "directional, under-powered, the target of the confirmatory phase". That was
   the pre-rerun wording. The eight-run result makes it significant, and the Conclusion
   (around line 1060) already says so. Change it to "significant, modest (+0.12)".
2. **The cited online pre-registration isn't in the archive.** The paper defers three
   times to "the pre-registered online confirmation" of the Study 3 checkpoint and
   stopping results (Threats, around line 1016; Study 3 caveat (iii); Conclusion).
   `stopping_analysis/REPORT.md` names a "hypothesis H-A" with "frozen online operating
   point p = 1". Neither H-A nor any online protocol appears in `PREREG_CONFIRMATORY.md`
   (H1–H5 only) or anywhere else in the pushed repositories. Either it exists only on
   `D:\` and needs committing, or the wording should be "a planned online confirmation".
   A reviewer who opens the archive will check this.
3. **The corrected calibrated run exists but isn't mentioned.** Threats reports the
   *voided* confirmatory run and says the bug was "fixed". The post-fix run is in
   `confirmatory/results/` (all four models, gates live), but the paper is silent about
   it. The committed prereg (§5) requires deviations to be reported. The paper doesn't
   claim that run as confirmatory, so this is only a transparency gap. One sentence would
   close it, e.g. that the corrected run was executed, is archived, and is exploratory
   input to the follow-up.
4. **`gate_sweep/RESULTS.md` collapse count:** task-only is listed as "2/10" there, while
   `results.json` records 9/10 (see `DESIGN_DECISION.md` §8).

## B. Fold into paper 2 (cheap, and the same harness and runs)

| item | where paper 1 raises it | how paper 2 absorbs it |
|---|---|---|
| Intervention family (edit vs. regularizer) | Discussion, "What the ablations isolate" | primary family, `DESIGN_DECISION.md` §3.1 |
| Per-model tuning ("could change their ranking") | Threats, External; §6 | secondary family at a fixed gate rate, §3.2 |
| Sham vs. ActReg not established (p = .31 at 8 runs) | Threats, Internal | powered by the gate × direction DiD at about 90 runs per cell; the selective-gate sham contrast comes with it |
| Neutral write-alone contrasts only nominal (p = .045/.059) | Threats, Internal | same runs, neutral prompt; add as a secondary hypothesis at no extra cost |
| Multi-class-safe neutral prompt | Study 3 fire-once; prereg §4 | use it in every paper-2 cell, since the prereg has already frozen it |
| Seed as the unit of analysis, not task | gate_sweep deviation D1 | registered as the primary statistic from the start |

## C. Worth a separate, small, pre-registered study: online checkpoint and stop

This is the most concrete near-term item, and it is **not** a Stage-1 question for
paper 2. Paper 1's Study 3 result ("restoring the best checkpoint recovers 100–104% of
the one-shot win") is offline and counterfactual-free on logged trajectories. It rests on
same-data-selected thresholds, and the patience-1 rule was a near-miss on logged data
(REPORT.md §5). `REPORT.md` §6 already specifies what the online run must confirm and the
logging schema. It needs:

- a frozen operating point (patience 1, metric plateau plus restore of the best
  checkpoint), fixed before generation;
- held-out tasks (the 36 bench-v3 tasks outside the 30-task v2 set are available);
- 3 adapter seeds (paper 1's trajectories used one), plus the recommended logging
  schema (probe score at every step, state hashes).

The cost is small: k = 8 steps × 66 tasks × a few arms × 3 seeds. The expected outcome
is close to certain, which is exactly why it can close a stated loop in paper 1 quickly
rather than headline a paper. Options are an addendum to paper 1's replication archive,
or a short confirmatory note. Commit its protocol (H-A) first, per A2.

## D. Later papers, not paper 2

1. **A test-free stop-or-select signal** (the Conclusion calls it "the central open
   problem"). Every protective mechanism in paper 1 leans on an executable oracle. The
   probe fails as a stop signal: AUC 0.53 on loop states, and conformal recalibration
   detects only about 16% of coupled states. This is the natural paper 3. The
   ingredients are paper 1's 480 logged gated probe scores and the attack suite, plus a
   signal that doesn't use LCOM4 as its own label. The probe-vs-proxy caveat in Study 3
   says a better label (for example the defense-in-depth scorer) is a prerequisite.
2. **Repository-context-aware refactoring.** The `pallets/click` probe gives 0.12
   joint-win against 0.53–0.69 on the synthetic bench, and the failure is module-level
   entanglement (imports, inheritance, private-helper contracts). Paper 1 calls this "the
   necessary next capability, orthogonal to the choice of control surface". It's a
   different paper, with a different harness and whole-repository context.
3. **Other quality facets.** Threats notes that coupling and complexity "await
   replication". The probe → causal check → regularized edit pipeline is metric-agnostic,
   so a second facet is mostly engineering. It becomes interesting only after paper 2
   settles what the regularizer actually contributes.
4. **Larger scale plus differential testing on real repositories** (Threats, "designated
   next phase"). This depends on D2.
5. **Longer, repair-capable loops** (test feedback in context) and **monitor-aware
   optimization pressure** (the obfuscation scope note in §Metric gaming). Both are
   scoped out explicitly. The second becomes relevant only if a probe is ever used as a
   training-time or selection-time target.

## Suggested order

1. A1–A4 (paper 1 edits, about an hour).
2. Paper 2 Stage-1 submission with B folded in.
3. C, run on the 3090 while paper 2 is under Stage-1 review. Stage-1 review restricts
   only paper-2 data, so running C then is allowed. Commit its protocol first.
4. D1 as paper 3.
