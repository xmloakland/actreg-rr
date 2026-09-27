# Paper 2 — where things stand, and what to do next

Written 2026-09-27 at the end of the session that shipped paper 1.

## Read this first

**This directory is the source of truth for paper 2.** A second copy of the
report exists at `D:\se_quality\paper_review\agent_systems\paper2\`. It is the
original and is now historical. Do not edit both — paper 1 cost a lot of effort
to keep two copies in step, and that was with one file.

## State

- Repo `xmloakland/actreg-rr` exists on GitHub, private, and is **empty**.
- Local commit `31db50e` has everything and has **not been pushed**. The push was
  killed when the machine ran out of memory, not because anything failed.
  First command of the next session:
  ```
  cd /d/actreg_rr && git push -u origin main
  ```
- Contents: `paper/` (main.tex, refs.bib, main.pdf — 13 pp.), `protocol/`
  (the frozen pre-registration, its amendment, the experimental protocol),
  `README.md`.

## What paper 2 is

A **Stage-1 Registered Report**: the pre-registered confirmatory test of the
claims paper 1 left underpowered or model-conditional. Target venue EMSE,
Registered Reports track; fallback IEEE TSE as a pre-registered study without the
two-stage mechanics. No confirmatory data has been collected. Last substantive
edit was 2026-08-25.

## The blocking task

**The report's motivation is out of date, not just its numbers.**

Its abstract quotes paper 1's three-run figures (pass 0.80 / 0.08 / 0.40) and
says the decisive contrast — ActReg + directive prompt against the directive
prompt alone — "was not significant at the pilot sample size."

Paper 1 has since been re-run from scratch on eight independent training runs.
The cells are now **0.73 / 0.23 / 0.47**, and that contrast is **+0.12, p=.004,
positive in 7 of 8 runs**. It is no longer non-significant.

So the first job is not a find-and-replace. A registered report justifies itself
by what remains uncertain, and one of its stated uncertainties has been resolved.
Someone has to decide what the confirmatory study is now *for*. The honest
candidates, in the order the evidence supports them:

1. **Cross-model generalization.** The strongest surviving open question. The
   anchor is strong on Qwen-3B, attenuated on StarCoder2, absent on Granite, and
   paper 1 now states plainly that its design cannot separate architecture,
   base-model headroom, and untuned transplanted hyperparameters. Per-model
   calibration of (l*, lambda, alpha, tau) across architectures is a clean,
   well-motivated confirmatory design that paper 1 itself sets up.
2. **The intervention family.** Paper 1's discussion (added at the advisor's
   request) concedes that much of the gain over base may come from the low-rank
   edit itself rather than the probe-guided regularizer, and that no contrast in
   that study separates the two. An arm varying the family while holding data
   fixed — full fine-tune, or an adapter at a different rank or locus — would
   settle it.
3. **Construct breadth.** LCOM4 alone, with a demonstrated gaming surface.
4. **The test-free setting**, which paper 1's conclusion names as the frontier.

(1) and (2) are the ones paper 1 explicitly hands forward.

## Facts the next session will need

Paper 1's final eight-run numbers, so paper 2 quotes them correctly:

| cell | neutral | directive |
|---|---|---|
| base | pass 0.77, LCOM4 0.01, joint 0.00 | 0.53 / 0.73 / 0.53 |
| steering | 0.57 / 0.02 / 0.00 | 0.30 / 0.79 / 0.30 |
| ActReg | 0.73 / 0.08 / 0.15 | 0.68 / 0.60 / 0.65 |
| task-only | 0.23 / 0.10 / 0.07 | 0.68 / 0.63 / 0.68 |
| sham | 0.47 / 0.02 / 0.03 | 0.61 / 0.54 / 0.58 |

Key contrasts, seed-paired over 8 runs:
- ActReg vs base, directive: joint +0.117 (p=.004, 7/8); pass +0.150 (p=.002)
- ActReg vs prompt-only (= base+directive): +0.12 joint, p=.004
- ActReg vs steering, directive: joint +0.350 (p<1e-4, 8/8)
- ActReg vs base, neutral: LCOM4 +0.074 (Wilcoxon p=.008, 8/8), pass unchanged
  (p=.51), joint +0.150 (p=.045)
- Anchor: ActReg vs task-only, neutral pass +0.500 (p=.001, 8/8)
- **Not** separable: ActReg vs task-only under the directive prompt
  (-0.029, p=.56). Paper 1 claims no ordering there.

## Where paper 1's material lives

- Repo `xmloakland/actreg`, branch `main` (named) and `submission` (anonymized).
- Anonymous mirror: `anonymous.4open.science/r/actreg-EE48`.
- Working tree: `D:\se_quality\paper_review\agent_systems\paper\`.
- Harness, corpora, eight-run results: `D:\actreg_repo\code\`, and
  `D:\se_quality\paper_review\agent_systems\feasibility\`.
- The eight-run reproduction, including raw model outputs:
  `...\feasibility\confirmatory\diagnostics\orig_repro_20260921\`, with its own
  `RECOVERY.md` explaining every file.

## Environment

conda env `papercrawl`; Python 3.11, torch 2.6.0+cu124, transformers 5.5.4,
peft 0.19.1. One RTX 3090. LaTeX via MiKTeX at `E:\MiKTeX\miktex\bin\x64\`.
Build: `pdflatex -> bibtex -> pdflatex -> pdflatex`.

**Shell gotcha that cost real time:** heredocs in this environment collapse `\`
to `\`. Writing LaTeX or Python-with-backslashes through `cat <<'EOF'` silently
corrupts row terminators and escape sequences. Use raw strings with single
backslashes, or build the string with `chr(92)`. Always render the PDF page and
look at it before believing an edit worked.
