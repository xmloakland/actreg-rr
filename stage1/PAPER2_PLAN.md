# Paper 2 plan: Stage-1 registered report

**Date:** 2026-09-28. Built on paper 1 as fixed (`xmloakland/actreg` @ `abb4641`).
This supersedes `DESIGN_DECISION.md` §3–5. That memo's evidence (§2) still stands, but
its arm choice does not (see §3.2 below). Target venue: EMSE registered report (fallback
TSE).

## 1. The paper in one sentence

*Does constraining a fine-tune to keep a validated probe direction readable anchor
correctness in the fine-tuning family practitioners actually use, and is the part that
depends on the probe direction real?*

Working title: **"Is the Correctness Anchor a Property of the Objective or of the Edit?
A Registered Report on Activation-Regularized Fine-Tuning for Code Refactoring."**

## 2. What paper 1 now hands forward, in its own words

Paper 1's Discussion now reads: *"What remains for the confirmatory phase is not the
existence of the combination effect but its size and its transfer: the per-model
calibration that would separate architecture from base-model headroom, and an arm that
varies the intervention family while holding the data fixed."* It also records these
as not established:

| paper 1 status | contrast | paper 2 role |
|---|---|---|
| **established** (8/8, p = .001) | anchor: ActReg > task-only, neutral pass | positive control in F1; primary test in F2 |
| established (p = .004, 7/8) | package > prompt-only | not re-tested as a hypothesis; reported descriptively |
| **not established** (p = .31) | ActReg > sham | recast as the gate × direction interaction (§4, H2) |
| not established (n.s. under directive) | ActReg vs. task-only, directive | H3: the edit, not the regularizer, carries the directive gain |
| nominal (p = .045/.059) | write-alone, neutral | secondary |
| model-conditional | anchor across models | RQ3, at a fixed gate rate |
| exploratory, sweep n = 10 | gate × direction DiD +0.45 | H2, now confirmatory |

The claim that paper 2 can promote from "conjecture" (main.tex §3.3, *"the causal
account of why that stabilizes correctness remains a hypothesis"*) is the mechanism: a
generic regularizer should not care how often it is switched on, while a
direction-specific one should.

## 3. Design

### 3.1 Base setting (held fixed; inherited from paper 1's frozen confirmatory harness)

- Model for RQ1–RQ2: Qwen2.5-Coder-3B-Instruct. Locus ℓ\* = output of layer 25 (hs 26).
  The frozen probe (w, b, scaler) is never re-fit.
- Data: the 90-pair behavior-preserving training corpus and `dev_corpus_bp.json` for
  calibration.
- Evaluation: **bench v3 (66 tasks)**. That is paper 1's 30 tasks plus 36 authored
  before any confirmatory generation.
- Prompts: the frozen multi-class-safe neutral prompt and the directive prompt, from
  PREREG §4. Paper 1's `confirmatory/bench_v3.py` already refuses the old wording.
- Decoding: greedy, every parameter pinned. Budget: 200 steps.
- Harness: `confirmatory/run_confirmatory.py`, not `p3_exp/`, because it has the
  gate-health assertions, the v3 bench and the dev calibration. Two changes are needed:
  (a) τ is set by **bisection to a target gate rate** instead of being re-fit, and (b)
  the family is added as a factor.

### 3.2 The family factor, revised after reading paper 1's method

Paper 1's edit is `h' = h + BAh` on the residual stream at one layer. A LoRA on the same
layer's `o_proj` has the same parameter count (8 × (2048+2048) = 32,768) and nearly the
same function class: an affine low-rank update written into the residual stream at L25.
It would not answer the reviewer's question. Paper 1's related work (citing ReFT on code)
already concedes LoRA is the stronger practitioner default. The question worth
registering is whether the anchor survives in *that*.

| family | what trains | params | role |
|---|---|---|---|
| **F1** residual edit | `h + BAh`, r = 8, at L25 only | 3.3 × 10⁴ | paper 1's family; replication and positive control |
| **F2** standard LoRA | r = 8, α = 16, on q, k, v, o, gate, up, down in all 36 layers | ≈ 1.5 × 10⁷ | practitioner default; the family test |
| F3 (optional, exploratory) | LoRA r = 8 on L25 `o_proj` only | 3.3 × 10⁴ | parameter- and locus-matched; separates weight space from activation space |

In every family, `L_align` is computed on the L25 residual output with the frozen probe,
and the gate `g(x)` is computed on the *base* activation. The gate is therefore
family-independent, and one τ gives the same ḡ in every family.

### 3.3 Cells (per family and per seed)

| objective | gate rate | prompts |
|---|---|---|
| task-only (λ = 0) | n/a (gate-independent; trained once) | neutral, directive |
| probe direction (λ\*) | 0.19 and 0.93 | neutral (both rates); directive at 0.19 |
| sham direction (λ\*, fresh orthogonal direction per seed) | 0.19 and 0.93 | neutral |

Untrained comparators (base neutral, prompt-only) are deterministic: one cell each.

**λ\* and the learning rate for F2** are chosen on the dev split *before* any bench-v3
generation. The rule is paper 1's: argmax dev joint-win over λ ∈ {0.3, 1, 3, 10} and lr
∈ {1e-4, 3e-4, 1e-3}, with ties broken by grid order. F1 keeps λ = 3, lr = 1e-3.
**Pin `--sham_lambda` to λ\*.** `p3_exp/train.py` defaults to 1.0; paper 1's published
runs passed 3.0 explicitly.

## 4. Research questions and hypotheses

**RQ1 (family).** Does the correctness anchor, and its direction-specific part, hold in
the standard-LoRA family?
**RQ2 (edit vs. regularizer).** Under the directive prompt, is the gain over prompt-only
carried by the fine-tune itself rather than by the alignment term?
**RQ3 (cross-model, secondary).** At a fixed gate rate, does the anchor transfer across
the four models, and does base-model headroom predict its size?

Confirmatory family (Holm over H1–H4, α = .05; the run is the unit; paired t primary,
Wilcoxon as sensitivity):

- **H1, anchor in F2.** Probe(0.19) − task-only > 0 on neutral pass.
- **H2, direction × gate.** [probe(0.19) − probe(0.93)] − [sham(0.19) − sham(0.93)] > 0
  on neutral pass, **pooled over F1 and F2**, with the family × DiD interaction reported
  with its CI. Pooling is what makes H2 affordable. The limitation is stated up front: a
  pooled test detects the average, so a null in one family is caught only by the
  secondary interaction estimate.
- **H3, the edit carries the directive gain.** Task-only − prompt-only > 0 on directive
  joint-win in F2. F1 already shows +0.146, 8/8, and is reported as replication.
- **H4, family-invariance of the anchor.** TOST: |anchor(F2) − anchor(F1)| < 0.20.

Secondary (no Holm; reported with CIs): the anchor as a preservation rate (runs within
0.20 of base neutral pass); ActReg vs. sham at 0.19 per family; neutral write-alone
(ActReg − base on mean-LCOM4 and joint-win); package − prompt-only; 170-pair corpus
cohesion; and the full RQ3 block (§5).

### 4.1 Outcome-neutral checks (registered-report requirement)

These must hold for the hypotheses to be interpretable. They are stated now so that a
failure cannot be reinterpreted afterwards.

1. **Positive control:** F1's anchor replicates on bench v3 (probe − task-only > 0 at
   one-sided α = .05). If it fails, H1–H4 are reported but not interpreted as tests of
   transfer.
2. **The collapse to protect against must exist in F2:** task-only F2 neutral pass is at
   least 0.15 below base. If F2's task-only arm does not collapse, the anchor has nothing
   to anchor there. H1 and H4 are then reported as **not applicable**, not as failures,
   and the paper's conclusion becomes "the collapse is family-specific". That is itself a
   finding about why the regularizer mattered in paper 1.
3. **Gate health:** every λ > 0 run has an achieved ḡ within 0.01 of target and a
   nonzero alignment term. The existing `assert_gate_healthy` covers this.
4. **Adapter divergence:** ‖probe − task-only‖ > 0 per seed. This guards against a
   recurrence of the voided-run bug.

### 4.2 Exclusions and deviations

These are inherited from the frozen PREREG §5: task exclusion only on a base
oracle-floor failure, decided before generation; crashes resumed from cache, never
partially reported; every deviation listed.

## 5. RQ3 (secondary): cross-model at a fixed gate rate

The same F1 cells on Qwen-3B, Qwen-7B, StarCoder2-3B and Granite-3B, with **ḡ = 0.19 set
by bisection per model** instead of calibrating τ. Calibrating τ put all four models at
ḡ = 0.87–1.00 in paper 1's archived run, which is exactly the regime where the sweep
shows direction specificity disappears (`DESIGN_DECISION.md` §2.1). λ, α from paper 1's
frozen grid on dev. Registered outputs: the per-model anchor, the preservation rate, and
base neutral pass as a pre-declared moderator. Reported descriptively. The stated limit:
*four models cannot separate architecture from headroom (§2.3 of the decision memo shows
headroom does not vary within a model), so RQ3 bounds the question rather than
answering it.*

## 6. Sample size (from `analysis/results/POWER.md`)

Two-sided α = .0125 (Holm worst case over four), power 0.90, seed SD at its one-sided 80%
upper bound from paper-1 data.

| hypothesis | SESOI | runs needed | at n = 48 per cell |
|---|---|---|---|
| H1 anchor (F2) | 0.20 | 24 | ok |
| H2 DiD, pooled over 2 families | 0.25 | 91 | 96 pooled: ok |
| H3 edit − prompt-only | 0.10 | 19 | ok |
| H4 TOST ±0.20 (power .8) | 0.20 | 18 per family | ok |
| positive control (F1 anchor, one-sided .05) | 0.20 | < 24 | ok |

**Proposal: 48 runs per cell per family.** Pilot SDs come from the old 30-task prompt
(repro8, sweep) and a saturated-gate run (confirm3). The pilot in §8 re-estimates the SD
under the frozen prompt and v3 bench, and n is fixed from that pilot before Stage-1
submission.

## 7. Compute (RTX 3090)

Evaluation takes about 4.0 min per 66-task cell (paper 1's 1.8 min per 30 tasks,
scaled). F1 trains in 0.5 min. F2 trains in an estimated 1.5 min (full backward through
36 layers; the pilot measures this). F2 adapters are merged before evaluation.

| block | runs | GPU-h |
|---|---|---|
| F1: 7 cells × 48 (5 trainings, 7 eval cells per seed) | 336 | ≈ 25 |
| F2: 7 cells × 48 | 336 | ≈ 29 |
| F2 calibration (12 λ × lr combos × 3 seeds, dev split) | 36 | ≈ 2 |
| RQ3: 3 further models × 5 cells × 24 (7B at 2.5×) | 360 | ≈ 32 |
| F3 exploratory: 5 cells × 12 | 60 | ≈ 5 |
| **total** | | **≈ 93 h, about 4 days on one card** |

## 8. Pilot (allowed before Stage 1; labelled as pilot)

1. **F2 feasibility:** implement LoRA with the alignment hook at L25. Run 3 seeds ×
   {task-only, probe@0.19} on the dev split. Confirm gate health, a falling `L_align`,
   adapter divergence, VRAM and time per run.
2. **SD re-estimate:** 6 seeds × {F1 probe@0.19, F1 task-only, F1 sham@0.19} on bench
   v3 with the frozen prompt. This sets the final n. It is a pilot of the variance, not a
   test of a hypothesis. Report it as such, and exclude these seeds from the confirmatory
   sample by drawing confirmatory seeds from a disjoint range (e.g. 100+).
3. F2 λ\*/lr calibration on dev (§3.3).

Cost is about 6 GPU-hours. None of it touches bench-v3 outcomes for F2.

## 9. Stage-1 manuscript outline (EMSE RR)

1. Introduction: paper 1's anchor and its two open questions; why a registered report.
2. Background: ActReg in one page; paper 1's evidence table (§2 here); gate-sweep result.
3. RQs and hypotheses (§4), with the outcome-neutral checks.
4. Method: families, cells, calibration rule, harness, data, bench v3.
5. Analysis plan: unit, tests, Holm, TOST, secondary analyses, exclusions, deviations.
6. Sample-size justification (§6), with `stage1/analysis/` as the reproducible source.
7. Pilot data (§8).
8. Threats: single task domain (LCOM4); F2 λ\*/lr tuned on dev while F1 inherits paper
   1's values (a calibration asymmetry, stated); RQ3's identification limit.
9. Timeline and data availability.

## 10. Timeline

| week | work |
|---|---|
| 1 | harness changes (bisection τ, family factor, F2 LoRA hook); unit tests on CPU |
| 1–2 | pilot on the 3090 (§8), about 6 GPU-h; fix n |
| 2–3 | write the Stage-1 manuscript; freeze the analysis script against synthetic data |
| 3 | submit Stage 1 |
| after in-principle acceptance | run the confirmatory block (about 4 days), then Stage 2 |

## 11. Decisions still yours

1. **F2 as standard all-layer LoRA** (recommended), or parameter-matched L25 `o_proj`
   LoRA? The latter is F3 here, kept as exploratory.
2. Keep F3 at all? It costs about 5 GPU-h.
3. H2 **pooled** over families (recommended, 48 per cell), or per family (about 90 in each of
   the four gate cells, roughly 1.5× the F1 and F2 compute)?
4. Is RQ3 in this paper or deferred? Deferring cuts about 32 GPU-h and a section. My
   lean is to keep it as a secondary block, because paper 1 names it explicitly.

## 12. Harness traps to carry forward

- `train.py --sham_lambda` defaults to 1.0. Pin it to λ\*.
- The λ > 0 training path is not bit-reproducible across sessions (gate sweep §6). The
  run is the unit, so this adds variance, not bias. Say so in Threats.
- A tiny τ perturbation (Δḡ = 0.0024) moved some adapters by up to 34% of their norm.
  Set τ by bisection once per model and freeze it; never re-fit it per run.
- Decoding: pin every generation parameter (checkpoint `repetition_penalty` trap;
  ENVIRONMENT.md).
- Paper 1 still defers to "the pre-registered online confirmation" in four places
  (Contribution 5 at main.tex:187; lines 882, 1027, 1091). No such protocol is in the
  archive. It is separate from paper 2, but paper 2's Background will cite paper 1, so
  settle it first (`FUTURE_WORK_FROM_PAPER1.md` §C).
