# Paper 2 plan: Stage-1 registered report

**Date:** 2026-09-28. Built on paper 1 as fixed (`xmloakland/actreg` @ `abb4641`).
This supersedes `DESIGN_DECISION.md` §3–5. That memo's evidence (§2) still stands, but
its arm choice does not (see §3.2 below). Target venue: EMSE registered report (fallback
TSE). Design decisions are closed (§11).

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

### 2.1 The advisor's direction, read from his edits to paper 1

The advisor made two substantive edits to paper 1: the ablation caveat (commit
`715070b`, now the Discussion paragraph "What the ablations isolate, and what they do
not") and the restated contribution (commit `7bbc79b`, Conclusion). Together they set the
direction for paper 2:

1. **Separate the architecture from the regularizer.** His caveat says much of the
   improvement over base *may* come from the learned low-rank edit rather than the
   probe-guided regularizer. It also says paper 1 isolates the regularizer's
   *incremental* contribution but not the *causal* contribution of the edit
   architecture. He names the missing arm: "a full fine-tune, or an adapter at a
   different rank or locus". Paper 2's family factor is that arm. It must be able to show
   the architecture *not* mattering, not only the regularizer mattering. That is why H5
   (below) is an equivalence test.
2. **Frame the contribution as systematic evaluation, not a method win.** His
   contribution sentence is "systematically evaluating what activation-level control adds
   to prompt-based control ... including the incremental role of the activation-alignment
   constraint beyond task fine-tuning". Paper 2 carries this forward unchanged in kind:
   the contribution is a controlled decomposition, not a better method. No hypothesis
   should be phrased as "ActReg beats X".
3. **Say it cautiously.** His wording is "suggest", "may arise", "remains tentative",
   "does not independently establish". A registered report suits this: the Stage-1
   Introduction states the interpretation as a suggestion to be tested, and the Stage-2
   Discussion is bound in advance by the registered hypotheses.
4. **Style:** his pass removed inline bold throughout paper 1. The paper-2 manuscript
   should use emphasis sparingly and never bold in running text.

The Introduction paragraph that states this is drafted in `manuscript/motivation.tex`.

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
- Decoding: greedy, exactly as paper 1 actually ran. Paper 1's archived `generate_batch`
  passes only `do_sample=False` and `pad_token_id`, so its numbers used the checkpoint's own
  `generation_config.json` (any `repetition_penalty`, the full EOS list). Paper 1's
  ENVIRONMENT.md claims decoding was pinned in code; the archived code does not do this.
  Paper 2 keeps the checkpoint configuration, forces greedy search, freezes the resolved
  values in the design file, and asserts them before every generation. Pilot item `decode`
  checks the match against paper 1's archived base-model cells. Budget: 200 steps.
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
| F3 (exploratory, decided) | residual edit `h + BAh` at L25, **r = 64** | 2.6 × 10⁵ | the advisor's "different rank": a within-family dose of the architecture |

A full fine-tune (the advisor's first option) does not fit 24 GB with standard Adam for a 3B
model. With bf16 weights, an 8-bit optimizer and gradient checkpointing it may. The pilot
(§8) checks this, and if it fits, a full-fine-tune task-only arm joins F3 as exploratory.
F2 is the confirmatory stand-in for "a different architecture" because it changes the
locus (all layers), the parameter space (weights, not activations) and the scale (≈450×
the parameters) at once.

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

**In-context data control (exploratory, no training).** The directive prompt plus 3
behavior-preserving training pairs as in-context examples, fixed before generation. It is
deterministic, so it adds one cell per prompt. It separates *the data* from *any weight
or activation change*. If it matches task-only under the directive, the directive gain
paper 1 attributes to "an edit trained on behavior-preserving data" is reachable without
an edit at all. That is the strongest version of the advisor's caveat, and it is nearly
free to test.

**λ\* and the learning rate for F2** are chosen on the dev split *before* any bench-v3
generation. The rule is paper 1's (`run_confirmatory.py::phase_calib`): train the probe
arm at the selective gate rate with seed 0 for each λ ∈ {0.3, 1, 3, 10} × lr ∈ {1e-4,
3e-4, 1e-3}, evaluate on the 24 dev pairs under the neutral prompt, and take the argmax of
(dev joint-win, dev mean-LCOM4 reduction). Remaining ties go by grid order (λ outer, lr
inner). All F2 arms use lr\*, and the sham uses λ\*. F1 keeps λ = 3, lr = 1e-3.
**Pin `--sham_lambda` to λ\*.** `p3_exp/train.py` defaults to 1.0; paper 1's published
runs passed 3.0 explicitly.

## 4. Research questions and hypotheses

**RQ1 (family).** Does the correctness anchor, and its direction-specific part, hold in
the standard-LoRA family?
**RQ2 (edit vs. regularizer vs. architecture).** Under the directive prompt, is the gain
over prompt-only carried by the fine-tune itself rather than by the alignment term, and
does it depend on the edit architecture?
**RQ3 (cross-model, secondary).** At a fixed gate rate, does the anchor transfer across
the four models, and does base-model headroom predict its size?

Confirmatory family (Holm over H1–H5, α = .05; the run is the unit; paired t primary,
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
- **H5, architecture-invariance of the directive gain.** TOST: |task-only(F2) −
  task-only(F1)| < 0.10 on directive joint-win. This is the advisor's question made
  testable. If H3 holds in both families and H5 holds, the gain over prompt-only is
  attributable to fine-tuning on behavior-preserving data rather than to the low-rank
  activation-edit architecture specifically. If H5 fails, the architecture matters, and
  the sign says which family carries more.

The interpretation grid for H1, H3 and H5 is fixed in advance:

| H3 (edit > prompt-only) | H5 (architecture-invariant) | H1 (anchor in F2) | reading |
|---|---|---|---|
| holds | holds | holds | the gain is from the data and the anchor is from the objective; neither is specific to the edit paper 1 used |
| holds | holds | fails | the gain is architecture-free, but the anchor is a property of the one-layer edit |
| holds | fails | any | the architecture carries part of the gain; the advisor's caveat is confirmed in its strong form |
| fails | any | any | in F2, fine-tuning does not add to the directive; paper 1's gain is family-specific |

Secondary (no Holm; reported with CIs): the anchor as a preservation rate (runs within
0.20 of base neutral pass); ActReg vs. sham at 0.19 per family; neutral write-alone
(ActReg − base on mean-LCOM4 and joint-win); package − prompt-only; and the full RQ3
block (§5). The 170-pair corpus is dropped: it is not budgeted, and paper 1 already
settled its contrast at n = 149.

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

The rule for non-finite training is added here:
- A run with a non-finite loss, gradient or parameters is never saved.
- Its whole (family, seed) group is excluded and replaced by the next unused seed.
- At most max(1, ⌊n/10⌋) replacements are allowed per family; more halts the study as a
  training failure, reported as such.
- The harness implements this (`design.seeds_for`); the analysis applies the same rule.

## 5. RQ3 (secondary): cross-model at a fixed gate rate

The same F1 cells on Qwen-3B, Qwen-7B, StarCoder2-3B and Granite-3B, with **ḡ = 0.19 set
by bisection per model** instead of calibrating τ. Calibrating τ put all four models at
ḡ = 0.87–1.00 in paper 1's archived run, which is exactly the regime where the sweep
shows direction specificity disappears (`DESIGN_DECISION.md` §2.1). λ, α from paper 1's
grid, chosen on dev by the same rule as F2 (probe arm at ḡ = 0.19, seed 0). There is no
steering arm in paper 2, so paper 1's α plays no role. Cells per model and seed (24 seeds):
task-only under both prompts, probe@0.19 under both prompts, and sham@0.19 under the
neutral prompt, plus the deterministic base and prompt-only cells. Registered outputs: the per-model anchor, the preservation rate, and
base neutral pass as a pre-declared moderator. Reported descriptively. The stated limit:
*four models cannot separate architecture from headroom (§2.3 of the decision memo shows
headroom does not vary within a model), so RQ3 bounds the question rather than
answering it.*

## 6. Sample size (from `analysis/results/POWER.md`)

Two-sided α = .01 (Holm worst case over five), power 0.90 (TOST: power 0.80), seed SD at
its one-sided 80% upper bound from paper-1 data.

| hypothesis | SESOI | runs needed | at n = 48 per cell |
|---|---|---|---|
| H1 anchor (F2) | 0.20 | 25 | ok |
| H2 DiD, pooled over 2 families | 0.25 | 95 | 96 pooled: ok, **tight** |
| H3 edit − prompt-only | 0.10 | 20 | ok |
| H4 TOST ±0.20 | 0.20 | 40 per family | ok |
| H5 TOST ±0.10 | 0.10 | 29 per family | ok |

**Planning SDs, one rule for all rows** (corrected 2026-09-28): each contrast uses its
seed-level SD at the one-sided 80% upper bound, from the source closest to paper 2's
regime:
- the anchor (H1, H4): the gate sweep at ḡ = 0.19, 10 runs, 0.184, bound 0.238;
- the DiD (H2): the same sweep, 0.479, bound 0.620;
- the directive contrasts (H3, H5): paper 1's value pooled over its sources, df = 15,
  0.082, bound 0.099.

An earlier version of this table took H4 and H5 at the point estimate (28 and 21). The
pilot report (`actreg2.pilot --report`) recomputes every row from the pilot SDs with this
same rule.
| positive control (F1 anchor, one-sided .05) | 0.20 | < 24 | ok |

**Proposal: 48 runs per cell per family, as a floor.** The pilot report sets n from the
pilot SDs pooled with the sweep's SDs of the same contrasts. Both come from the same model,
family and gate rates, although the sweep used the 30-task bench and the old neutral
prompt. The pooled SD has 14 degrees of freedom instead of 5; this rule is
fixed before the pilot. With six pilot seeds alone, the 80% bound would inflate the SD by
1.46× and give n > 48 about half the time. If the pilot SD equals the sweep's, the pooled
rule gives n = 48 (H2 needs 43 per family, H4 36). n rises only if the pilot is genuinely
noisier. The harness refuses to freeze an n above 96 per cell, or a requirement it cannot
meet, rather than inflating the budget silently. Pilot SDs come from the old 30-task prompt
(repro8, sweep) and a saturated-gate run (confirm3). The pilot in §8 re-estimates the SD
under the frozen prompt and v3 bench, and n is fixed from that pilot before Stage-1
submission.

## 7. Compute (RTX 3090)

Evaluation takes about 4.0 min per 66-task cell (paper 1's 1.8 min per 30 tasks,
scaled). F1 trains in 0.5 min. F2 trains in an estimated 1.5 min (full backward through
36 layers; the pilot measures this). F2 adapters are evaluated unmerged (exact).

| block | runs | GPU-h |
|---|---|---|
| F1: 7 cells × 48 (5 trainings, 7 eval cells per seed) | 336 | ≈ 25 |
| F2: 7 cells × 48 | 336 | ≈ 29 |
| RQ3: 3 further models × 5 cells × 24 (7B at 2.5×) | 360 | ≈ 32 |
| F3 exploratory (r = 64): 5 cells × 12 (task-only and probe@0.19 under both prompts, sham@0.19 neutral) | 60 | ≈ 5 |
| in-context data control: 2 deterministic cells | 2 | < 0.2 |
| pilot, incl. F2 and RQ3 calibration on dev (§8) | 62 | ≈ 5 |
| **total** | | **≈ 96 h, about 4 days on one card** |

### 7.1 Single-card schedule (one RTX 3090)

Everything above runs on one card; paper 1 ran all four models, 7B included, on the same
3090. The card runs one job at a time, so order matters. The queue below is in priority
order, so a stopped queue still leaves the confirmatory core complete. The harness
resumes from its per-cell cache, so a reboot or a Windows update costs only the cell in
flight.

| order | block | GPU-h | cumulative | what is complete at this point |
|---|---|---|---|---|
| 0 | pilot (§8), before Stage 1 | ≈ 5 | 5 | n, τ, F2 and RQ3 calibration frozen; full-FT feasibility known |
| 1 | F1 core: 7 cells × 48 | ≈ 25 | 30 | positive control; F1 half of H2, H4, H5 |
| 2 | F2 core: 7 cells × 48 | ≈ 29 | 59 | **all of H1–H5**: the registered report's confirmatory claims |
| 3 | in-context control, F3 (r = 64) | ≈ 5 | 64 | exploratory decomposition |
| 4 | RQ3: three further models | ≈ 32 | 96 | secondary cross-model block |

Running around the clock, blocks 1–2 take about 2.5 days and the whole queue about 4 days.
At about 12 hours a night, the confirmatory core takes about 5 nights and everything takes
about 8.

**Lean option: stop after block 3.** This drops RQ3 (−32 GPU-h), leaving about 65 GPU-h in
total. The confirmatory claims do not change, and RQ3 becomes the "next study" paragraph
that paper 1 already motivates. Choose this before Stage 1, because a registered report
cannot drop a registered block afterwards without a deviation.

**Memory on 24 GB.** F1 peaks at about 8 GB (paper 1). F2 keeps paper 1's fp16 base weights (≈ 6 GB),
trains only the LoRA factors, backpropagates through all 36 layers, and is evaluated
unmerged (merge-and-restore in fp16 is not exact). The review's estimate is about 15–16 GB
at 1024 tokens, so gradient checkpointing (switched on above 20 GB) will likely not be
needed. The Qwen-7B evaluations fit, as they
did in paper 1. The full fine-tune is the only item that may not fit (§8, item 4). If it
does not, it is dropped with a sentence in Threats, and nothing registered depends on it.

## 8. Pilot (allowed before Stage 1; labelled as pilot)

1. **F2 feasibility:** implement LoRA with the alignment hook at L25. Run 3 seeds ×
   {task-only, probe@0.19} on the dev split. Confirm gate health, a falling `L_align`,
   adapter divergence, VRAM and time per run.
2. **SD re-estimate:** 6 seeds × F1 {task-only, probe@0.19, probe@0.93, sham@0.19,
   sham@0.93}, neutral prompt, bench v3 with the frozen prompt. The saturated cells are
   included because H2's variance, which sets n, cannot be estimated without them. This
   sets the final n. It is a pilot of the variance, not a
   test of a hypothesis. Report it as such, and exclude these seeds from the confirmatory
   sample by drawing confirmatory seeds from a disjoint range (e.g. 100+).
3. F2 λ\*/lr calibration on dev (§3.3).
4. **Decode check** (item `decode`, minutes, no GPU): the pilot's base-model cells on bench
   v3 must reproduce paper 1's archived calibrated-run base cells, which used the same bench,
   prompts, dtype and budget. The threshold is at least 64/66 identical extracted
   generations per prompt. Freeze refuses otherwise, unless the difference is understood
   and described.
5. **F2 fp16 gradient check** (item `f2grad`, minutes; runs before items 1 and 3, which
   train F2 at the scale it chooses): gradients of L_align alone for the F2 LoRA factors,
   in fp16 at loss scales 1, 2¹⁰ and 2¹⁴, at an adapter state where A and B both receive
   gradient. The rule has three parts:
   - The chosen scale is the smallest whose gradient agrees with the fp16 gradient at the
     largest scale (cosine ≥ 0.999, norm ratio in [0.99, 1.01]). Comparing fp16 with fp16
     isolates underflow from forward-precision effects.
   - The choice is adequate only if the largest scale reaches cosine ≥ 0.95 against an fp32
     reference (gradient checkpointing).
   - It is also adequate only if five full-objective steps at the worst grid point stay
     finite.

   Freeze refuses an inadequate scale, or an F2 calibration made at a different scale. F1 keeps scale 1, which
   keeps it bit-identical to paper 1. This addresses the review's concern that the F2 probe
   objective may be weakened by fp16 gradient underflow, biasing H1, H2 and H4 toward null.
6. Full fine-tune fit check: one task-only step of a full fine-tune of the 3B model
   (bf16, 8-bit Adam, gradient checkpointing), on the longest examples. Record peak VRAM
   and time per step. This
   decides whether the advisor's first option joins F3 as exploratory. It uses no
   benchmark data.

7. RQ3 calibration: per-model λ on dev at ḡ = 0.19 (4 grid points × 3 models, seed 0).

Cost is about 5 GPU-hours: 2.3 for item 2, about 2 for items 1, 3 and 7 together, and minutes
for items 4–6. None of it touches bench-v3 outcomes for F2.

**Blindness, disclosed.** F2 is blind: no F2 outcome on bench v3 exists before Stage 1.
F1 is not fully blind. Paper 1's archived calibrated run (`confirmatory/results/`, saturated
gates, 3 seeds) and pilot item 2 both produce F1 outcomes on bench v3. So the F1 halves of
the positive control, H2, H4 and H5 are not blind, and the Stage-1 text says so. Paper 2
also supersedes paper 1's PREREG confirmatory study (its own hypothesis family, run as the
unit, τ by bisection, n from power), and declares each departure.

## 9. Stage-1 manuscript outline (EMSE RR)

1. Introduction: paper 1's anchor and its two open questions; the advisor's caveat as
   the motivating interpretation, stated cautiously (`manuscript/motivation.tex`); the
   contribution as systematic evaluation; why a registered report.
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

## 11. Decisions (made 2026-09-28)

The author delegated these five decisions. Each is recorded with its reason so the
Stage-1 text can state it.

1. **Second family: standard all-layer LoRA (r = 8, α = 16, q/k/v/o/gate/up/down, all 36
   layers).** It is the family practitioners use and that paper 1's related work concedes
   is stronger on code. It also changes locus, parameter space and scale at once, which
   is the "different architecture" the advisor's caveat asks for. The same-layer
   `o_proj` LoRA is dropped as too close to F1.
2. **Keep both the rank-64 arm and the full fine-tune check, as exploratory.** The
   rank-64 arm (about 5 GPU-h, 12 runs per cell) is the advisor's "different rank". The
   full fine-tune check is a single training step in the pilot to measure peak VRAM
   (minutes). If it fits in 24 GB, a task-only full fine-tune arm (12 runs, both prompts)
   joins the exploratory block; if not, it is dropped with one sentence in Threats.
   Neither is in the confirmatory family, so neither can change what is registered.
3. **H5 is confirmatory.** It is the advisor's question made testable, and it costs no
   extra runs (it compares cells that H3 already needs). Holm is over H1–H5 at α = .05,
   and every hypothesis is powered at n = 48 under that correction (§6).
4. **H2 is pooled over F1 and F2**, with the family × DiD interaction reported as a
   secondary estimate with its CI. Testing each family separately would need about 95
   runs per gate cell per family, roughly 1.5× the core compute on a single card, for a
   question (does specificity differ by family?) that the interaction estimate already
   addresses descriptively. The limitation (a pooled test detects the average) is stated
   in §4.
5. **Keep the cross-model block (RQ3) as secondary, and run it last** (block 4 of §7.1).
   Paper 1 names per-model calibration as one of the two things left for the
   confirmatory phase, so omitting it would leave half of that sentence unaddressed.
   Running it last means the confirmatory claims are complete after block 2, whatever
   happens to the queue. If block 4 cannot be completed, that is reported as a deviation
   under PREREG §5, not dropped silently.

Nothing is left open on design. What remains is execution: harness changes, then the
pilot, then fixing n from the pilot SDs (§6, §8).

## 12. Harness and runbook

The harness is `harness/` (package `actreg2`); `harness/README.md` is the runbook. It
reproduces paper 1's training loop bit-for-bit for F1, and paper 1's scoring on every
cached generation re-scored (264/264). It runs the pilot, freezes the design, runs blocks
1–4 resumably on one card, and applies the confirmatory analysis in this section's form.
The Stage-1 manuscript draft is `paper2/main.tex`.

An independent adversarial review of the harness (2026-09-28) found two blockers:
- the analysis refused a normal run tree because the pilot's deterministic cells shadowed
  block 1's;
- a non-finite training run would have been saved and counted as a "collapse".

Both are fixed with regression tests, as are its should-fix items:
- a sentinel n;
- a divergence check that a rerun bypassed;
- non-atomic adapter saves;
- no adapter-to-cell provenance;
- a gate check that could not fail;
- the H1-not-applicable reading;
- two missing secondaries;
- truncated in-context prompts;
- queue ordering after a budget stop;
- revision and decoding pinning.

## 13. Harness traps to carry forward

- `train.py --sham_lambda` defaults to 1.0. Pin it to λ\*.
- Paper 1's decoding was the checkpoint's own configuration, not "pinned in code" as its
  ENVIRONMENT.md says. Correct ENVIRONMENT.md in paper 1's archive, and use the frozen
  snapshot in paper 2.
- The λ > 0 training path is not bit-reproducible across sessions (gate sweep §6). The
  run is the unit, so this adds variance, not bias. Say so in Threats.
- A tiny τ perturbation (Δḡ = 0.0024) moved some adapters by up to 34% of their norm.
  Set τ by bisection once per model and freeze it; never re-fit it per run.
- Decoding: use the checkpoint's own generation config with greedy search forced, as
  paper 1 actually did (§3.1); freeze the resolved snapshot and assert it.
- Paper 1 still defers to "the pre-registered online confirmation" in four places
  (Contribution 5 at main.tex:187; lines 882, 1027, 1091). No such protocol is in the
  archive. It is separate from paper 2, but paper 2's Background will cite paper 1, so
  settle it first (`FUTURE_WORK_FROM_PAPER1.md` §C).
