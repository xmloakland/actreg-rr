# Paper 2 harness (`actreg2`): runbook

Everything paper 2 needs to go from the pilot to the Stage-2 results on one RTX 3090. The
design it implements is `stage1/PAPER2_PLAN.md`; the manuscript is `paper2/main.tex`.

## What was verified before any GPU time (CPU, 2026-09-28)

- The vendored bench v3 passes its frozen 67-check gate, and all 66 tasks pass their own
  behavior test on the original source (oracle floor).
- Re-scoring 264 of paper 1's cached generations with this harness reproduces every stored
  `test_pass`, `joint`, `mean_red` and `scoreable` value.
- The F1 training loop reproduces paper 1's `p3_exp/train.py::train_one` **bit for bit**
  for the probe, task-only and sham objectives (`tests/test_gate_trainer.py`).
- Every family is an exact no-op at initialization; LoRA detaches back to the identical
  modules; only intervention parameters receive gradients.
- An end-to-end smoke run (tiny offline model, 3 tasks) goes pilot → report → freeze →
  blocks 1–4 → a no-op rerun (`tests/test_pipeline_smoke.py`).
- The confirmatory analysis reproduces the pre-registered reading on simulated data for
  each outcome pattern (`tests/test_analysis.py`).

`python -m pytest -q tests` runs all of it in about a minute on CPU.

## Layout

```
harness/
  assets/            frozen inputs from paper 1, with SHA-256 in PROVENANCE.json
  actreg2/
    config.py        every protocol constant (families, gate targets, seeds, SESOIs)
    families.py      F1 / F2 / F3 behind one Intervention interface
    gate.py          base-model gate scores, tau by bisection, gate-health guard
    trainer.py       one training run: L = L_task + lambda * g * L_align
    evaluate.py      bench / dev cells, in-context control
    scoring.py       paper 1's validity rules;  codeutil.py: LCOM4, extraction, tests
    bench.py         frozen bench loader, self-check gate, oracle floor
    design.py        the jobs of each block;  store.py: on-disk layout
    run.py           resumable queue runner;  pilot.py;  freeze.py;  analysis.py
    preflight.py     workstation check
  tests/             CPU tests (tiny offline Qwen2-architecture model)
  run_pilot.ps1      pilot driver (Windows)
  run_queue.ps1      nightly confirmatory driver (Windows)
```

Outputs go to `<repo>/runs/` (git-ignored), or to `ACTREG2_OUT` if set.

## Steps

**0. Get the branch onto the workstation.** On `D:\actreg_rr`:

```
git fetch origin claude/funny-thompson-tox3m6
git merge --allow-unrelated-histories origin/claude/funny-thompson-tox3m6
```

**1. Environment** (paper 1's pinned stack):

```
conda create -n actreg2 python=3.11 -y
conda activate actreg2
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r harness\requirements.txt
```

**2. Check.** From `harness\`:

```
python -m pytest -q tests          # about 1 minute, CPU
python -m actreg2.preflight        # GPU, versions, hashes, bench gate, weight cache
```

**3. Pilot**, allowed before Stage 1. It takes about 5 GPU-hours (one night) and is
resumable:

```
.\run_pilot.ps1
```

It runs five items:

- `sd`: F1 at every gate cell, 6 seeds, on bench v3. This sets n.
- `f2feas`: F2 on the dev split, 3 seeds.
- `f2calib`: F2 λ × lr on dev.
- `rq3calib`: the per-model λ on dev.
- `fitcheck`: one full-fine-tune step, to see whether it fits.

It ends with `runs\pilot_report.json`: the pilot SDs and the n each hypothesis needs.

**4. Fill the manuscript's red `\PILOT{}` markers** from these files:

| marker | file |
|---|---|
| F2 feasibility (gate, L_align, divergence, VRAM, time) | `runs\ledger.jsonl` (`__F2__` train lines, `distinct` lines); adapter `meta.diag` |
| per-run SDs and final n | `runs\pilot_report.json` |
| λ\*, lr\*, the dev grid | `runs\qwen3b\calib_F2.json` |
| τ per model | `runs\<model>\taus.json` |
| RQ3 λ per model | `runs\<model>\calib_F1.json` |
| full fine-tune | `runs\qwen3b\fitcheck.json` |

**5. Freeze the design and commit it** before submitting Stage 1:

```
python -m actreg2.freeze
git add harness\frozen\design.json && git commit -m "Freeze paper-2 design"
```

The confirmatory blocks refuse to run without this file and stamp its SHA into every
cell. Cite the commit hash in the Stage-1 manuscript.

**6. After in-principle acceptance: the confirmatory queue.** Run it nightly:

```
.\run_queue.ps1 -MaxHours 12
python -m actreg2.run --status
```

Blocks 1 and 2 (all of H1–H5) take about 54 GPU-hours. Block 3 (exploratory) takes about
5, and block 4 (RQ3) about 32. A stopped queue always leaves every cell with the same
number of runs, because jobs run seed by seed.

**7. Results:**

```
python -m actreg2.analysis        # writes runs\RESULTS.md and runs\RESULTS.json
```

The analysis refuses smoke cells, cells made under a different frozen design, and pilot
seeds.

## Disk

F2 adapters are stored in fp32, so they are evaluated exactly as trained. Each is about
60 MB, and block 2 trains 240 of them, about 15 GB. F1 and F3 adapters are under 2 MB
each. Cell files, which keep every generation for audit, total about 150 MB.

## Guards that stop a run (by design)

- **Asset hash mismatch, or bench gate failure.** A frozen input changed.
- **Gate collapse or gate off target** (achieved ḡ more than 0.01 from 0.19 or 0.93).
  This is outcome-neutral check 3.
- **Bit-identical adapters across objectives for a seed.** This is outcome-neutral check
  4, and the signature of paper 1's voided-run bug.
- **Decoding not pinned** (for example, a checkpoint's `repetition_penalty`).
- **A confirmatory block with no frozen design,** or an evaluation with a missing
  adapter.
