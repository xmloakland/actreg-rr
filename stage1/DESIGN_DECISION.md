# Paper 2, Stage 1: the design decision, with evidence

**Date:** 2026-09-27. **Status:** decision input. Nothing here edits the paper-2 draft.

> **Superseded in part (2026-09-28):** §§3–5 (design, sample size, compute) are replaced by
> `PAPER2_PLAN.md`, which changes the second family from a same-layer LoRA to a standard
> all-layer LoRA after a closer reading of paper 1's method. The evidence in §2 stands.

## 0. Read this first: what this session could and could not see

- `xmloakland/actreg-rr` was **empty on GitHub** when this session started. The two local
  commits (`31db50e`, `4f10ebd`) and `HANDOFF.md` on `D:\actreg_rr` were never pushed, so
  the current paper-2 draft was not visible here. This memo does not rewrite the draft. It
  supplies the evidence and the decision the draft is blocked on.
- The historical copy (`se_quality/paper_review/agent_systems/paper2/`) is not in the
  pushed `se_quality` repository either.
- Everything below is computed from paper 1's committed data (`xmloakland/actreg` @
  `c051ab1`) by the scripts in `stage1/analysis/`. Every input file's SHA-256 is in
  `stage1/data/p1_cells.manifest.json`. **No paper-2 data was collected.** A Stage-1
  registered report must not have its confirmatory data yet, so this session trained
  nothing. See §6.

**To reconcile:** on `D:\actreg_rr`, run
`git fetch origin claude/funny-thompson-tox3m6` and then
`git merge --allow-unrelated-histories origin/claude/funny-thompson-tox3m6`. The branch
started from an empty remote, so it shares no ancestor with your local `main`. It adds only
`stage1/` and `.gitignore` and does not overlap your commits. After that, push `main`.

## 1. Why the original framing no longer holds

The draft's decisive contrast (H4: ActReg+directive vs. prompt-only, joint-win) was "not
significant at the pilot sample size". The eight-run rerun resolved it:
**+0.117, p = .004, 7/8 runs** (reproduced exactly by `test_power.py`). A registered report
earns its place by what is still uncertain, so H4 can no longer be its centrepiece. Paper 1
leaves two open questions:

- **Q1, cross-model calibration.** Paper 1's design cannot separate architecture,
  base-model headroom, and untuned hyperparameters (main.tex §6, around line 661).
- **Q2, intervention family.** Most of the directive-prompt gain may come from the low-rank
  edit itself rather than the regularizer. No paper-1 contrast varies the family while
  holding the data fixed (main.tex around line 975).

## 2. New evidence from paper 1's own data (exploratory re-analysis)

### 2.1 Gate regime confounds the cross-model comparison

Paper 1's gate-rate sweep (`confirmatory/diagnostics/gate_sweep/`) found that the
direction-specific part of the anchor depends on the gate rate. At selective rates
(ḡ ≈ 0.1–0.5), ActReg beats sham. At saturated rates (0.7–0.93), the order reverses.
The gate × direction difference-in-differences is **+0.453, 8/10 runs, p_W = .020**, and it
is the only sweep claim that clears both interval methods.

The per-model calibrated run in `confirmatory/results/` (λ, α, τ selected on a dev grid,
which is not the untuned transplant reported in paper 1's Table 3) ended up with training
gate means of **0.93 (Qwen-3B), 1.00 (Qwen-7B), 1.00 (StarCoder2), 0.87 (Granite)**. On
Qwen-7B and StarCoder2, τ = ∞. All four models were therefore trained in the regime where
direction specificity disappears. The gate is live, because the adapter weights diverge
across arms (‖A3−A4‖ ≈ 1.7–2.4), so this is not the voided-run bug. It does mean that
**any cross-model difference in the anchor is also a gate-regime difference.** Calibrating
τ per model does not hold the regime fixed. Fixing the target gate rate (bisection on τ, as
the sweep did) does.

### 2.2 Under calibration, correctness is not preserved on two of four models

A run *preserves* correctness if its neutral pass is at least base pass minus a margin.
The margin is swept over 0.10, 0.20 and 0.30 in `results/POWER.md`.

| model (base neutral pass) | ActReg | sham | task-only |
|---|---|---|---|
| Qwen-3B, eight-run rerun (0.77) | 7/8 | 3/8 | 1/8 |
| Qwen-3B, calibrated (0.59) | 3/3 | 2/3 | 1/3 |
| StarCoder2-3B, calibrated (0.76) | **0/3** | 0/3 | 0/3 |
| Granite-3B, calibrated (1.00) | **0/3** | 0/3 | 0/3 |

(margin 0.20) On StarCoder2 and Granite, every adapter damages correctness, ActReg
included. A calibration that leaves ActReg below base on every run has not transferred.
That is the concrete form of Q1.

### 2.3 Within-model headroom cannot be varied by difficulty

The obvious way to separate headroom from architecture is to vary headroom inside one
model. Difficulty strata do not do this, because Granite's base passes 1.00 on easy,
medium and hard tasks alike. Stratifying by the base's own per-task outcome does not
moderate the anchor on the study model either. On Qwen-3B the anchor (ActReg − task-only,
neutral pass) is +0.38 on tasks the base fails and +0.37 on tasks it passes. It does
differ on Qwen-7B (+0.13 vs +0.46) and StarCoder2 (+0.10 vs +0.28), so the evidence is
mixed. **Headroom has to be manipulated across models (or by an explicit weakening
manipulation). It cannot be read off strata.** With four models, it cannot be separated
from architecture. That is a limit to register, not something to fix.

### 2.4 The regularizer has a generic part and a direction-specific part

At ḡ = 0.19 (10 runs), ActReg − task-only = **+0.647 (10/10)**, and a random-direction sham
− task-only = **+0.373 (8/10)**. The sham recovers about 59% of the anchor. The advisor's
concession ("the edit may carry most of the gain") applies to the directive prompt. Under
the neutral prompt, the data point to a three-way decomposition: edit family, generic
regularization, and probe direction. Only the last one is gate-sensitive.

## 3. Recommendation

**Lead with Q2 (intervention family) as the primary hypothesis family. Carry Q1 as a
secondary family at a fixed gate rate.** Reasons:

1. Q2 can be identified with one model. Q1 cannot be identified with four (§2.3), whatever
   the sample size.
2. Q2 answers the concession paper 1 makes in print, and paper 1 already specifies the arm
   that would settle it: "a full fine-tune, or an adapter at a different rank or locus".
3. The mechanistic claim that separates "probe direction" from "any regularizer" is the
   gate × direction interaction (§2.1). Q2 can test it in a second family. If it
   replicates there, it is a property of the objective and not of LoReFT.
4. Most of Q1 reduces to a design control, holding ḡ fixed across models. The residual
   architecture-versus-headroom question is registered as descriptive, with its limit
   stated up front.

### 3.1 Proposed primary design (Q2)

Qwen2.5-Coder-3B. Same training corpus, bench v3 (66 tasks), training budget, and frozen
probe as paper 1.

| factor | levels |
|---|---|
| intervention family | LoReFT rank 8 @ L25 (paper 1) · LoRA rank 8 on the same layer (parameter-matched) |
| objective | task-only (λ = 0) · sham direction · probe direction |
| gate rate (λ > 0 arms) | 0.19 (selective) · 0.93 (saturated), τ set by bisection |
| prompt | neutral (primary) · directive (for H2-4 only) |

Per family and seed, that is 5 neutral cells. Task-only is gate-independent and is trained
once.

**Primary hypotheses (one-sided, Holm over the family, α = .05):**

- **H2-1, anchor transfers.** In the LoRA family, probe − task-only > 0 on neutral pass at
  ḡ = 0.19.
- **H2-2, direction specificity transfers.** In the LoRA family, the gate × direction DiD is
  > 0.
- **H2-3, anchor size is family-invariant.** TOST equivalence: |anchor(LoRA) −
  anchor(LoReFT)| < 0.20.
- **H2-4, the edit carries the directive gain.** Pooled over families, task-only − prompt-only
  > 0 on directive joint-win. This tests the concession directly.

### 3.2 Secondary design (Q1)

The same five cells on all four models at **fixed ḡ = 0.19**, with λ and α from paper 1's
frozen grid. Registered outcomes: the per-model anchor, the preservation rate (§2.2), and
base neutral pass as a pre-declared moderator. The report is descriptive. The limit
("four models cannot separate architecture from headroom") is stated at Stage 1, not
discovered at Stage 2.

## 4. Sample size (from `results/POWER.md`)

Unit: the training run. Test: two-sided paired t, α = .0125 (Holm worst case over four),
power 0.90, seed SD at its one-sided 80% upper bound. Run-level SD is dominated by training
variance. Runs are bimodal, since sham and task-only runs either hold or collapse. The
binomial task-sampling SD is only 0.06 at 66 tasks, so **more tasks will not buy power;
more runs will.**

| contrast | observed (runs) | SD (ub) | SESOI | runs needed |
|---|---|---|---|---|
| anchor, probe − task-only @0.19 | +0.647 (10/10) | 0.238 | 0.20 | **24** |
| gate × direction DiD | +0.453 (8/10) | 0.620 | 0.25 | **91** |
| gate × direction DiD | | | 0.30 | 65 |
| family-invariance TOST, ±0.20 | n/a | √2·0.193 | 0.20 | 18 per family (power .8) |
| directive: edit − prompt-only | +0.146 (8/8) | 0.105 | 0.10 | 19 |
| anchor as preservation rate (Fisher) | 7/8 vs 1/8 | n/a | 0.85 vs 0.20 | 16 |

**The DiD sets the sample size.** At SESOI 0.25, it needs about **90 runs per cell**.

## 5. Compute budget (RTX 3090, paper 1's timings)

Training is about 0.5 min per adapter. Evaluation is about 4.0 min per 66-task cell (1.8 min
per 30 tasks, scaled).

| design | runs | GPU-hours |
|---|---|---|
| Q2 primary: 2 families × 5 neutral cells × 90 runs | 900 | ≈ 68 |
| + directive cells for H2-4: 2 families × 2 arms × 24 runs | 96 | ≈ 7 |
| Q1 secondary: 4 models × 5 cells × 24 runs (7B takes about 2.5× as long) | 480 | ≈ 50 |
| **total** | | **≈ 125 h, about 5 days on one card** |

This is feasible on the existing desktop. The DiD SESOI is the main cost lever: 0.30
instead of 0.25 cuts the Q2 primary by about 30%.

## 6. Why nothing was trained in this session

- A Stage-1 registered report is reviewed *before* confirmatory data exists. Running the
  Q2 arms now would turn it into a Stage-2 submission and void the format's protection.
  Pilot data is allowed, but paper 1's data already covers the pilot role, as §2 shows.
- The cloud container has no GPU (4 CPUs, 15 GB RAM). A 3B-parameter training and
  generation cell would take hours per run on CPU and would not match paper 1's numerics.
- **One pilot is worth running on the 3090 before submission:** a LoRA-family feasibility
  smoke test. It would train 3 seeds of probe@0.19 and task-only, then check the
  gate-health assertions and adapter divergence. It establishes that the LoRA arm is
  implementable (the analogue of paper 1's `reft_feasibility.md`) without testing a
  hypothesis. Label it as a pilot in the Stage-1 text.

## 7. Decisions needed from you

1. **Q2-led, as recommended, or Q1-led?**
2. **Second family: LoRA rank 8 at L25, parameter-matched as proposed, or a full fine-tune?**
   A full fine-tune of 3B does not fit in 24 GB with the Adam optimizer state.
3. **DiD SESOI: 0.25 (about 90 runs per cell) or 0.30 (about 65)?**
4. Push `D:\actreg_rr` `main`, so the next session can rewrite the draft's framing
   directly against this memo.

## 8. A slip found in paper 1's artifacts

`confirmatory/diagnostics/gate_sweep/RESULTS.md` §2 says task-only has "2/10 collapses".
Its own `results.json` records `n_collapse: 9`, and 9 of the 10 per-run values are below
the 0.25 threshold. The manuscript does not cite that number, but the file claims that
nothing in it is hand-entered. Correct it before the replication archive is frozen.
