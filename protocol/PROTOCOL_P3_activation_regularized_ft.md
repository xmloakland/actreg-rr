# PROTOCOL — P3: Activation-Regularized Fine-Tuning for Maintainability-in-the-Loop

**A staged, end-to-end, falsifiable feasibility experiment**

**Date:** 2026-06-26 · **Branch:** `research/activation-engineering-agent-systems`
**Machine:** single RTX 3090 (24 GB), Windows 11 · **Stack (protected, do not touch):**
torch 2.6.0+cu124 · transformers 5.5.4 · peft 0.19.1 · pyvene 0.1.8 (pyreft pinned/unusable — use the hand-rolled hook)

> **One line.** Stage 0 + Stage 1 are a complete, publishable-either-way single-pass feasibility test
> that finishes in days on one 3090. Stage 2 is its natural trajectory extension — build the loop only
> if Stage 1 goes green.

---

## 0. What "P3" is, precisely

Fine-tune **only the reviewer/refactor agent** so a probe-readable **cohesion direction** is kept active
during generation — gated to fire only when the input *looks* high-coupling — and show the behavior
change is **durable across a multi-step loop**, where inference-time steering decays.

This is the durable, in-the-loop version of the project's strongest prior null
(*"probe-decodable ≠ vector-steerable; prompt ≫ fragile inference steering"*). The fine-tune is the
proposed answer to that null.

### Grounding numbers this design is anchored to (all measured, in this repo)
| Fact | Value | Source |
|---|---|---|
| Cohesion direction is linearly decodable | **AUC 0.977 @ L26** (0.955 @ L20, 0.903 @ L8), GroupKFold by `pair_id` | `feasibility/probe_feasibility.md` |
| Magnitude is **not** linearly recoverable | R²(diff→ΔLCOM4) = **−0.20** | same |
| Hand-rolled LoReFT hook trains on frozen 3B | **0.00106 % params, 8.6 GB, 14.5 s / 80 steps**, loss 0.235→0.016 | `feasibility/reft_feasibility.md` |
| Corpus | **170 real Extract-Class pairs**, graded `delta_lcom4`, `relative_lcom_reduction`, `complexity_label` | `artifacts/ist2026/paperA_cohesion/corpus_real/corpus.parquet` |
| Sham / G-KILL controls | RandomScalar floor + within-source permutation | `src/se_quality/ist2026/null_sham.py` |
| **No agent loop exists** | all "trajectory/planner/reviewer" hits are slide-deck strings | `feasibility/infra_audit.md` |

---

## 1. The three feasibility questions (layered)

- **Q1 — READ stands up?** Is the cohesion direction a real signal, not a surface cue? Must pass a
  **shuffle-label null** (AUC → ~0.5) and an **alpha-rename / format-normalize** structure control
  (AUC survives). *Neither has been run yet — this is the gate.*
- **Q2 — single-step WRITE works?** Can activation-regularized FT lower LCOM4 on a **held-out** set
  **without dropping pass-rate**, **beat sham** (not an infra artifact), and **beat task-only FT**
  (the regularizer adds something)?
- **Q3 — trajectory holds?** In a **minimal k≤8-step loop**, does the gain persist step-over-step while
  inference steering decays? This is P3's heart and the only part needing new infra.

---

## 2. Structure: three stages, ordered by risk↑ / reuse↓

| Stage | Question | New infra | Can start | Verdict gate |
|---|---|---|---|---|
| **0 · READ controls** | Q1 | ~0 (extend `probe_feasibility.py`) | **today** | C1 null collapses to ~0.5 → proceed |
| **1 · single-step WRITE** | Q2 | act-reg loss + arm harness (single-pass) | after Stage 0 green | A3>A5 & pass-rate non-inferior → proceed |
| **2 · trajectory loop** | Q3 | minimal reviewer loop (~300 LOC, no Docker) | after Stage 1 green | P3 stable, A2 decays |

---

## 3. Data & the executability prerequisite (resolve FIRST)

- **Main corpus:** the 170-pair LCOM4 corpus. Group by `pair_id`, **GroupKFold** so before/after never
  straddle a split (no leakage from near-duplicate code).
- **Fixed held-out set:** reserve **34 pairs (20 %)** by `pair_id`, stratified on `complexity_label`,
  **never seen** by probe-fit or FT. All final metrics are on this set only. Train on the other 136.
- **Pass-rate guardrail needs executable code. Decide before Stage 1:**
  - **Default — differential testing.** If corpus `before`/`after` are runnable: feed both the *same*
    batch of random/fuzzed inputs, assert identical outputs ⇒ behavior preserved. No test suite needed.
  - **Fallback — attached executable set.** If not runnable: bolt on **~30–50 self-contained Python
    refactoring tasks with embedded unit tests**, used only for the correctness arm.
  - **Action:** sample 10 corpus pairs, check importability/runnability. Record the decision in
    `feasibility/exec_decision.md`. *Q2's guardrail has no meaning until this is settled.*

---

## 4. Method recipe (exact)

- **Backbone:** Qwen2.5-Coder-3B-Instruct (matches probe + ReFT feasibility). 7B = cross-arch replication, later.
- **Intervention locus ℓ\*** = probe-best layer **L26** (AUC 0.977); add **L20** (0.955) as robustness.
- **Write mechanism:** the validated hand-rolled LoReFT hook `h' = h + B(A·h)`, rank 8, **only A,B
  trainable, base fully frozen**. (Init `B=0` so step 0 == base; `A ~ N(0,1e-3)`. Keep A,B in fp32.)
  Do **not** install pyreft / downgrade transformers — the 40-line hook in `reft_smoke.py` is the deliverable.
- **Probe:** freeze the Stage-0 linear probe `(w, b)` at ℓ\*; direction `d = w / ‖w‖`.
- **Losses:**
  - `L_task` = token cross-entropy on the `after_code` (refactored) continuation, target-span masked
    (reuse `reft_smoke.py` budgeting: tokenize target first, prompt gets the remainder).
  - `L_align` = `−log σ(w·h' + b)` evaluated at ℓ\* on the **target-span positions** — pushes the edited
    activation to the probe's "high-cohesion" side.
  - **Gate** `g(x) = σ(κ·(τ − s(x)))`, where `s(x)` = probe score on the **base** (un-intervened) input
    activation; fires softly only when the input looks high-coupling. `τ` = Youden point of the Stage-0
    probe ROC; `κ=10` (soft). Hard variant `g=1[s<τ]` as ablation.
  - **Total:** `L = L_task + λ · g · L_align`.
- **Design constraint (hard):** Stage 0 showed direction is readable but magnitude regression R²≈−0.20.
  ⇒ the probe is used **only as a direction / gate switch, never to regress ΔLCOM4 magnitude.**
- **Sweep:** `λ ∈ {0, 0.3, 1, 3}` (λ=0 = task-only ablation), `τ` = Youden, rank = 8, **≥3 seeds**
  (feasibility ReFT was single-seed — multi-seed is mandatory here).

---

## 5. Arms + controls (sham is mandatory)

| Arm | Content | Role |
|---|---|---|
| **A0** | Base, frozen, as-is | floor |
| **A1** | Prompt-only ("reduce coupling / raise cohesion") | current-practice baseline |
| **A2** | Inference steering `h + α·d` @ ℓ\* (reuse `scripts/v2/caa_baseline.py`, α-sweep) | the fragile incumbent |
| **A3** | **P3 = activation-regularized FT** (LoReFT hook, λ>0, gated) | **treatment** |
| **A4** | Task-only adapter (λ=0, same data, same param count) | isolates *regularizer vs. just good examples* |
| **A5** | **Sham / null** (random ⊥ direction `d_⊥` in `L_align` **and** shuffled-label probe), compute-matched | **G-KILL: A3 ≈ A5 ⇒ artifact** |

**READ controls (Stage 0):**
- **C1 — shuffle-label null:** permute labels → AUC must collapse to ~0.5 (proves 0.977 isn't leakage).
- **C2 — alpha-rename / format-normalize:** identifiers → `v0,v1,…`, normalize whitespace/format →
  does AUC survive? (rules out "after-code just has more classes / surface lexical cues").

---

## 6. Metrics & evaluation protocol

- **Primary:** held-out **ΔLCOM4** (lower better) + coupling/fan-out as secondary deterministic metrics.
  Report effect size + **bootstrap CI**; all arms compared **paired on the same held-out tasks**.
- **Guardrail:** **pass-rate** (differential testing / behavior preservation). Win = **joint**:
  *cohesion improves **and** correctness doesn't drop.*
- **Diff minimality:** edit distance / changed-LOC, to block score-gaming by destructive rewrites.
- **Interpretability self-check:** is the probe **still readable** on the A3 model at ℓ\*? (tests whether
  READ↔WRITE coupling — "built-in monitor" — survives the fine-tune).
- **Stage 2 (per-step):** along a k≤8 trajectory log `(LCOM4, pass-rate, diff-size)` each step; is P3 flat
  while A2 decays?

---

## 7. Go / No-Go (thresholds nailed down)

- 🟢 **GREEN (feasible):** A3 vs A0 ΔLCOM4 improves **and** bootstrap 95 % CI excludes 0, **and**
  pass-rate non-inferior to A0 (margin ≥ **−2 pp**), **and** A3 significantly **> A5**.
  *Bonus:* A3 > A4 (regularizer adds increment); probe still readable on A3.
- 🟡 **Publishable negative:** READ controls all pass but **A3 ≈ A5** (can't write it in) → a clean
  replication of *"probe-decodable ≠ vector-steerable"* at the FT level. Still a paper.
- 🔴 **Recycle:** **C1 doesn't collapse to ~0.5** → leakage. Fix the data before anything else.

---

## 8. Compute / time budget

Probe ≈ 111 s; one LoReFT train ≈ 15 s. **Training the whole grid** (6 arms × 4 λ × 3 seeds × {L20,L26})
is **minutes** of GPU. The real cost is **evaluation** (computing LCOM4 + running differential tests).
**Stages 0–1 ≈ a few days on one 3090.** Stage 2's cost is **building the loop**, not GPU.

---

## 9. Risks & mitigations

| Risk | Mitigation |
|---|---|
| No agent loop exists | Stage 2 = **minimal** harness: k≤8 steps, self-contained Python, embedded tests, **no Docker / no SWE-bench**. ~300 LOC. |
| Pass-rate needs executable code | Differential testing by default; attached executable set as fallback (§3). **Resolve before Stage 1.** |
| Probe keys on surface cues | C2 alpha-rename / format-normalize control. |
| Single corpus / single model | Acknowledge as limitation; 7B + second arch (Granite/DeepSeek) as later replication. |
| Library conflict | Hand-rolled LoReFT hook throughout; never touch the shared `papercrawl` stack. (`pip install multiprocess` would unblock pyreft, but is **not** required.) |
| Single-seed feasibility | ≥3 seeds everywhere in this protocol. |

---

## 10. Reuse map (don't rebuild)

| Need | Reuse |
|---|---|
| Probe + direction extraction | `feasibility/probe_feasibility.py`, `src/se_quality/discovery/probing.py` |
| LoReFT hook (write mechanism) | `feasibility/reft_smoke.py` (`LowRankReFT`, layer-locator, target-span budgeting) |
| Inference steering (A2) | `scripts/v2/caa_baseline.py`, `src/se_quality/steering/inject.py` |
| Sham / null (A5, C1) | `src/se_quality/ist2026/null_sham.py` |
| Generate-and-score / Axis-1 eval | `src/se_quality/ist2026/eval/{generate_and_score,code_bench,validity}.py` |
| Cost comparison (ReFT vs hook vs LoRA) | `scripts/ist2026/paperD_cost_study/benchmark.py` |
| Corpus | `artifacts/ist2026/paperA_cohesion/corpus_real/corpus.parquet` |

---

## 11. RESULTS (executed 2026-06-27, this machine)

Full end-to-end run complete. See `FINDINGS_P3.md` (narrative) and `RESULTS_P3.md` (tables) + figures.
- **Stage 0 GREEN:** L26 AUC 0.976; shuffle-null 0.517; alpha-rename **0.928** (survives); τ=2.73.
- **Stage 1 → 🟡 YELLOW:** A3 act-reg FT is the strongest cohesion writer (ΔLCOM4 **+1.15 [0.75,1.61]**),
  significantly beats **sham** (+0.69 [0.32,1.10]) and **task-only FT** (+0.64 [0.29,1.06]) — the regularizer
  is the active ingredient — but pass-rate collapses (**−0.62 [−0.86,−0.36]**) because the corpus
  (`real_before_derived_after`) teaches behavior-breaking refactors. Steering (A2) barely moves cohesion
  (+0.17, CI∋0), replicating the prior steering-is-fragile null. Joint criterion fails on correctness.
- **Stage 2:** A3's cohesion write **persists** across k=8 steps (LCOM4 held ~1.1) where A2 is weaker (1.6)
  and decays in correctness (−0.031/step) — durability supported on the cohesion axis; A3 correctness
  floored at 0 from step 1 (broken at source, not decay).
- **Fix path YELLOW→GREEN:** behavior-preserving training signal (façade-preserving targets /
  diff-test-filtered corpus / correctness loss term); rerun the identical harness.

Implementation: `p3_exp/` (common, exec_bench, train, eval_arms [resumable], stage2_loop, summarize, plot_results, run_all).

## 12. Execution checklist

- [x] **Stage 0a** — run `stage0_read_controls.py`: real probe + C1 shuffle-null + C2 alpha-rename. Gate on C1→0.5, C2 survives. *(GREEN 2026-06-27)*
- [x] **Stage 0b** — record ℓ\* (=L26), Youden τ, and the held-out `pair_id` list → `feasibility/holdout_split.json`.
- [x] **§3** — settle executability; write `exec_decision.md`. *(fallback: 14-task embedded-test bench)*
- [x] **Stage 1** — act-reg loss on the LoReFT hook; A0–A5 × λ × 3 seeds; ΔLCOM4 + pass-rate on held-out; §7 gates. *(YELLOW 2026-06-27; corpus fix → BP corpus 2026-06-27)*
- [x] **Stage 2** — minimal k≤8 reviewer loop; per-step persistence of A3 vs A2. *(v1 run 2026-06-27 — confounded: A3 pass floored at 0 by the broken corpus)*

## 13. EXTENSION — 2026-07-10 journal-readiness runs (executed this date)

Motivated by (a) the control-surface framing of the review — *agent behavior changes only at
prompt-time and during inference; the fine-tune is a **learned** inference-time intervention,
trained offline, deployed on a frozen base* — and (b) a journal-readiness review that found
four blocking gaps. New scripts in `p3_exp/`, all resumable:

- [x] **`stage1_stats_fix.py`** — honest paired contrasts + Wilcoxon for every Stage-1 arm pair.
  **Found + fixed a reporting bug:** the §7 gate "A3 vs A0 CI excludes 0" had been marked PASS
  using A3's *absolute* CI; the *paired* contrast is +0.40 [−0.35, +1.14] (p=0.31) — fails at
  n=24. The mechanistic contrasts (vs sham p=.0026, vs task-only p=.0019, vs steering p=.0019)
  all hold. → `results/stage1_paired_fix.json`
- [ ] **`probe_coupling.py`** — the §6 READ↔WRITE self-check, previously unreported: frozen-probe
  AUC on held-out codes with the A3/A4/A5 hooks active + probe-score shift on before-codes.
  → `results/probe_coupling.json`
- [ ] **`factorial_eval.py`** — prompt×arm factorial {A0,A2,A3v1,A3v2,A4v2,A5v2}×{neutral,directive}
  ×3 seeds + best-of-4 selection baselines (oracle & metric-only), per-task paired CIs, Wilcoxon,
  joint-win rate (pass AND cohesion↑), diff-minimality, and the prompt×FT **interaction** estimate.
  → `results/factorial_results.json`
- [ ] **`stage2_v2.py`** — the durability rerun with the *behavior-preserving* adapters: 6 arms
  (base/prompt-only/steer+prompt/A3v2+prompt/A3v2-neutral/sham+prompt), k=8 × 14 tasks, per-step
  pass + mean-LCOM4 + joint-win + diff-sim. This is the clean test of the P3 durability thesis —
  v1's was confounded. → `results/stage2_v2_trajectory.json`
- Figures: `p3_exp/plot_v2.py` → `results/fig_factorial.png`, `results/fig_stage2_v2.png`.
