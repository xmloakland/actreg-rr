# Paper 2: status (2026-09-28)

Branch `claude/funny-thompson-tox3m6` of `xmloakland/actreg-rr`. This replaces the
`HANDOFF.md` that exists only on `D:\actreg_rr` (never pushed).

## Where things are

| what | where | state |
|---|---|---|
| Stage-1 plan (design, H1–H5, n, compute, decisions) | `stage1/PAPER2_PLAN.md` | final; all 5 design decisions made (§11) |
| Evidence behind the plan (re-analysis of paper-1 data) | `stage1/DESIGN_DECISION.md` §2, `stage1/analysis/` | done; 10 tests pass |
| Paper 1 follow-ups (what it defers, and to where) | `stage1/FUTURE_WORK_FROM_PAPER1.md` | done |
| Stage-1 manuscript | `paper2/main.tex` → `paper2/main.pdf` (19 pp) | drafted; compiles clean; red `\PILOT{}` markers for pilot numbers + 2 red `\AUTHOR{}` markers |
| Harness | `harness/` (package `actreg2`), runbook `harness/README.md` | implemented; adversarially reviewed; two review rounds, all findings fixed; 43 CPU tests pass |

## What was verified (CPU only, this container)

- Paper 1's published numbers reproduce from its archived per-seed data (anchor +0.50,
  8/8; package vs. prompt-only +0.117, 7/8; sweep DiD +0.453, 8/10).
- The paper-2 harness scores 264/264 of paper 1's cached generations identically.
- The F1 training loop reproduces paper 1's `train_one` bit for bit (probe, task-only
  and sham).
- The full queue, from pilot through freeze, blocks 1–4 and a no-op rerun, runs end to
  end on a tiny offline model.
- The frozen analysis gives the pre-registered reading for each simulated outcome pattern.

## What was NOT done, and why

- **No training or evaluation on a real model.** This container has no GPU, and its
  network policy blocks Hugging Face and the PyTorch wheel index, so the Qwen weights
  cannot be fetched. Everything that needs the 3090 is scripted and waiting.
- **Stage 1 deliberately has no confirmatory data.** The pilot is allowed and is the only
  GPU work before submission.

## Next steps (in order)

1. Merge this branch on the workstation (`harness/README.md` step 0), then run
   `python -m pytest -q tests` and `python -m actreg2.preflight`.
2. `.\run_pilot.ps1`: about 5 GPU-hours, one night.
3. Fill the 12 `\PILOT{}` markers. `harness/README.md` step 4 maps each marker to the file
   that holds its value.
4. `python -m actreg2.freeze`, then commit `harness/frozen/design.json` and cite its commit
   hash in the manuscript.
5. Settle the 2 `\AUTHOR{}` markers: the anonymous mirror URL, and the draft AI-use
   disclosure. The disclosure differs from paper 1's on purpose: AI assistance designed
   and drafted much of this protocol, so paper 1's "no AI designed any experiment" wording
   would be untrue here.
6. Switch the class to `svjour3` for EMSE (header comment of `main.tex`), trim toward the
   page limit, and submit Stage 1.
7. After in-principle acceptance: `.\run_queue.ps1 -MaxHours 12` nightly (about 91
   GPU-hours; H1–H5 are complete after the first 54), then `python -m actreg2.analysis`.

## Open items the author should know about

- **Paper 1's decoding was not what its docs say.** `ENVIRONMENT.md` states that every
  decoding parameter is pinned in `p3_exp/common.py`. The archived `generate_batch` passes
  only `do_sample=False` and `pad_token_id`. So every paper-1 number used each checkpoint's
  own `generation_config.json`, including any non-unit `repetition_penalty` and the full EOS
  list. Paper 1's main.tex says the same thing at lines 439–441 ("until we fixed every
  decoding parameter explicitly ... all sampling parameters set explicitly"). The results
  are not necessarily wrong, but the claim does not match the archived code. Check whether
  a newer `common.py` exists on `D:` that was never committed. Paper 1's reproduction README
  says the published table came from the pre-audit code, which is the unpinned version.
  Then correct either the claim or the archive before paper 1's replication package is
  frozen. Paper 2 decodes exactly as paper 1 actually did, and pilot item `decode` verifies
  it against paper 1's archived base-model cells.

- Paper 1 still refers to "the pre-registered online confirmation" in four places
  (main.tex lines 187, 882, 1027, 1091). No such protocol is in its archive. Commit one or
  reword those lines to "planned".
- F1 is not fully blind: paper 1's archived calibrated run and the pilot produce F1
  outcomes on bench v3 before Stage 1. The manuscript discloses this (§7, Threats). F2 is
  blind.
- n = 48 is a floor. The pilot report pools the pilot SDs with the gate sweep's (a rule
  fixed in advance), so n stays at 48 unless the pilot is genuinely noisier than the sweep.
  Freeze refuses an n above 96.
- F2 trains LoRA through fp16 activations. Pilot item `f2grad` measures gradient underflow
  and freezes a static loss scale by a pre-stated rule. F1 keeps scale 1, which stays
  bit-identical to paper 1.
- Non-finite training runs are excluded as whole (family, seed) groups and replaced, up to
  10% per family; beyond that the study halts (manuscript §5, plan §4.2).
