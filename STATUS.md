# Paper 2: status (2026-09-30)

Branch `main` of `xmloakland/actreg-rr` (the cloud branch `claude/funny-thompson-tox3m6` is
merged into it). The pilot has been run; the design is frozen; the Stage-1 manuscript has
every pilot number filled in.

## Done on the workstation (RTX 3090), 2026-09-29/30

- Env `actreg2` (miniconda): torch 2.6.0+cu124, transformers 5.5.4, peft 0.19.1,
  bitsandbytes. 44 CPU tests pass; preflight passes.
- Fix: `core.autocrlf` rewrote the hashed assets -> `.gitattributes` keeps
  `harness/assets/**` byte-exact (eecf7c7).
- Fix: f2grad's cosine was computed in fp32 and read 1.0013 for a vector against itself ->
  float64 + regression test (07e9609). Rerun still selects loss scale 1.
- Pilot: 2.9 GPU-h of train/eval. A power failure hit during rq3calib; all adapters and
  cells verified against their hashes and the run resumed.
- Frozen design `harness/frozen/design.json` (75536cb): **n = 60** (H4 binding),
  F2 lambda* = 0.3, lr* = 3e-4, loss scale 1, taus for all four models, RQ3 lambdas.
- `paper2/main.tex`: all `\PILOT{}` markers filled; n, power table, compute and queue
  tables, schedule and abstract updated to n = 60 (about 113 GPU-h in total); new
  Table 7 (per-run pilot values). Compiles to 20 pp.

## Findings the author should look at before submitting

1. **n rose from 48 to 60.** The pre-registered pooling rule; the pilot anchor SD (0.324)
   exceeded the sweep's (0.184) because two of six task-only runs collapsed. Budget grows
   from ~96 to ~113 GPU-h.
2. **F2 calibration is a 5-way tie** at dev joint-win 1.000 (same mean_red 1.118); grid
   order picked lambda 0.3. The dev split barely discriminates for F2. Stated in §4.4/P5.
3. **Qwen-7B RQ3 calibration: dev joint-win 0.000 at every lambda**; lambda = 1 chosen on
   LCOM4 reduction alone. Stated in P7.
4. **Full fine-tune fits** (18.8 GB, 1.3 s/step, 8-bit AdamW) but the harness does not
   schedule full-FT runs; a new red `\AUTHOR{}` marker in P6 asks you to add or defer them.

## Next steps (author)

1. Settle the three `\AUTHOR{}` markers (anonymous mirror URL, AI-use disclosure, full-FT).
2. Switch to `svjour3` for EMSE (header of `main.tex`) and submit Stage 1.
3. Only after in-principle acceptance: `.\run_queue.ps1 -MaxHours 12` nightly, then
   `python -m actreg2.analysis`. **Never start the queue before acceptance.**

Pilot outputs live in `runs/` (git-ignored, local to the workstation). Back them up.

## Open items carried over from 2026-09-28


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
