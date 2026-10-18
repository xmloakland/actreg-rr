# Paper 2 harness (`actreg2`): runbook

Everything paper 2 needs to go from the pilot to the Stage-2 results on one RTX 3090. The
design it implements is `stage1/PAPER2_PLAN.md`; the manuscript is `paper/manuscript/main.tex`.

## What was verified before any GPU time (CPU, 2026-09-28)

- The vendored bench v3 passes its frozen 67-check gate, and all 66 tasks pass their own
  behavior test on the original source (oracle floor).
- Re-scoring 264 of paper 1's cached generations with this harness reproduces every stored
  `test_pass`, `joint`, `mean_red` and `scoreable` value.
- The F1 training loop reproduces paper 1's `p3_exp/train.py::train_one` **bit for bit**
  for the probe, task-only and sham objectives, given the same gate vector
  (`tests/test_gate_trainer.py`; fp32 on CPU). Gates are computed in float64, as in paper 1's
  gate sweep, whose float32 control was also bit-identical.
- Every family is an exact no-op at initialization; LoRA detaches back to the identical
  modules; only intervention parameters receive gradients.
- An end-to-end smoke run (tiny offline model, 3 tasks) goes pilot → report → freeze →
  blocks 1–4 → a no-op rerun (`tests/test_pipeline_smoke.py`).
- The confirmatory analysis reproduces the pre-registered reading on simulated data for
  each outcome pattern (`tests/test_analysis.py`).

An independent adversarial review then found two blockers and about ten should-fix issues.
All are fixed and covered by regression tests (see `stage1/PAPER2_PLAN.md` §12).

`python -m pytest -q tests` runs all of it (about 40 tests) in about a minute on CPU.

**Decoding.** Paper 1's archived code never pinned decoding; its numbers used each
checkpoint's own `generation_config.json`, despite what its ENVIRONMENT.md says. This
harness does the same, forcing only greedy search. The resolved configuration is frozen
per model, asserted before every generation, and checked end to end by pilot item `decode`
against paper 1's archived base-model cells.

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

It runs seven items:

- `sd`: F1 at every gate cell, 6 seeds, on bench v3. This sets n.
- `decode`: the regenerated base cells must reproduce paper 1's archived ones.
- `f2grad`: F2 L_align gradients in fp16 at three loss scales, which picks F2's static
  loss scale. The items after it train F2 at that scale.
- `f2feas`: F2 on the dev split, 3 seeds.
- `f2calib`: F2 λ × lr on dev.
- `rq3calib`: the per-model λ on dev.
- `fitcheck`: one full-fine-tune step on the longest examples, to see whether it fits.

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
| decode check | `runs\qwen3b\decode_check.json` |
| F2 loss scale, gradient agreement | `runs\qwen3b\f2grad.json` |

**5. Freeze the design and commit it** before submitting Stage 1:

```
python -m actreg2.freeze
git add harness\frozen\design.json && git commit -m "Freeze paper-2 design"
```

The confirmatory blocks refuse to run without this file. Every adapter and cell carries its
SHA, and a job counts as done only if made under it. Cite the commit hash in the Stage-1
manuscript. Freeze refuses:
- an infeasible n, or one above 96 per cell;
- an inadequate F2 loss scale, or an F2 calibration made at a different scale;
- a missing decoding snapshot or model revision (pass `--accept-no-revision` for weights
  loaded from a local path);
- a failed decode check, unless you pass `--accept-decode-mismatch` after explaining the
  difference;
- any smoke artifact.

**6. After in-principle acceptance: the confirmatory queue.** Run it nightly. A block that
stops on the budget ends the night, so a later block never starts early:

```
.\run_queue.ps1 -MaxHours 12
python -m actreg2.run --status
```

Blocks 1 and 2 (all of H1–H5) take about 54 GPU-hours. Block 3 (exploratory) takes about
5, and block 4 (RQ3) about 32. A stopped queue always leaves every cell with the same
number of runs to within one, because jobs run seed by seed; the analysis pairs over
common seeds and reports n per test.

**7. Results:**

```
python -m actreg2.analysis        # writes runs\RESULTS.md and runs\RESULTS.json
```

The analysis refuses smoke cells, cells made under a different frozen design, and pilot
seeds.

## Disk

F2 adapters are stored in fp32, so they are evaluated exactly as trained. Each is about
60 MB (plus a small JSON sidecar with its provenance and SHA-256), and block 2 trains 240
of them, about 15 GB. F1 and F3 adapters are under 2 MB
each. Cell files, which keep every generation for audit, total about 150 MB.

## Guards that stop a run (by design)

- **Asset hash mismatch, or bench gate failure.** A frozen input changed.
- **Gate collapse or gate off target** (achieved ḡ more than 0.01 from 0.19 or 0.93).
  This is outcome-neutral check 3.
- **Bit-identical adapters across objectives for a seed.** This is outcome-neutral check
  4, and the signature of paper 1's voided-run bug.
- **Decoding differs from the frozen snapshot**, or the model revision differs from the
  frozen one.
- **Non-finite loss, gradient or parameters** in any training run. The run is refused and
  never saved, so a diverged run cannot pose as a "collapse".
- **Gate positive control:** for qwen3b, paper 1's τ = 2.7314 must still give mean gate
  0.18757 ± 0.005. Cached base scores must also match a fresh recomputation.
- **An evaluation prompt longer than its limit** (1024 tokens, or 4096 for the in-context
  control). It is refused, never truncated.
- **An adapter whose file hash, frozen SHA or τ no longer matches its sidecar.**
- **More non-finite (family, seed) groups than the pre-registered 10% per family.** Up to
  that limit, a non-finite run excludes its whole group, which is replaced by the next
  unused seed; the queue continues and the exclusion is logged.
- **A confirmatory block with no frozen design,** or an evaluation with a missing
  adapter.

## Exploratory follow-up queue (`actreg2.nextexp`, not pre-registered)

Three open explanations of "plain F1 collapses (neutral pass 0.40), plain F2 does not
(0.57)": the learning rate (F1 1e-3 vs F2 3e-4), the narrow synthetic training data, and
the layer the edit acts on. `actreg2/nextexp.py` tests each with 12 runs per cell at seeds
200-211 (disjoint from every other seed). Every trained cell is evaluated on bench v3
under the neutral and the directive prompt with the confirmatory decoding and scoring.

| P | cells |
|---|---|
| 1 (learning rate) | BASE; D1 F2 task lr 1e-3; D2a/D2b F2 probe lr 1e-3, λ 0.3 / 3; D3 F1 task lr 3e-4; REF1 F1 task lr 1e-3 (paired reference) |
| 2 (real data) | R1/R2 F1 task / probe (λ 3) lr 1e-3; R3/R4 F2 task / probe (λ 0.3) lr 3e-4; trained on the 170 real pairs |
| 3 (locus) | L1 F1 task edit at layer 5/15/35; L2 F1 probe edit at 5/15/25 (L_align read at 25); L3 LoRA on {25}, {5}, {20..30}; REF2 all-layer F2 task lr 3e-4 |

228 trainings and 458 evaluations, about 29.5 GPU-hours (7.9 + 7.1 + 14.4), costed at
the observed 80 s per F2 training, 165 s per F1 bench cell and 1.4x that for any LoRA
cell. Priority 1 runs first and every priority runs seed by seed, so a partial run is
still usable.

Priorities 4 and 5 take the question to the other models (RQ2-RQ4), at 5 runs per cell
(seeds 300-304, disjoint from every other seed). Each F1 edit acts at the model's probe
locus unless stated, L_align is always read there with the frozen probe, and the gate is
0.19 at the model's frozen τ (`frozen/design.json` "taus").

| P | cells (all F1 rank 8, both prompts) |
|---|---|
| 4 (E2: λ x lr) | for qwen7b (probe hidden 26), sc2_3b (26), granite3b (16): BASE; task-only at lr 3e-4 and 1e-3; probe at λ {1, 3, 10} x lr {3e-4, 1e-3}. 8 trained cells per model, fresh seeds (the block-4 cells are not reused) |
| 5 (E3: depth) | qwen7b edit at hidden 20, sc2_3b at hidden 22 (= round(0.72 x layers), qwen3b's probe depth); task-only and probe λ 3, lr 1e-3 |
| 5 (E3: multi-layer) | three summed rank-8 edits, each with its own A, B: qwen3b hidden {16, 21, 26}, qwen7b {14, 20, 26}, sc2_3b {16, 22, 26}; task-only and probe λ 3, lr 1e-3; plus E3r, qwen3b's single probe-locus edit (task-only, probe λ 3) at the same seeds as the paired reference |

Priority 4 is 120 trainings and 246 evaluations, about 18.4 GPU-hours (qwen7b 10.2, sc2_3b
4.1, granite3b 4.1); priority 5 is 60 and 120, about 9.0 (target 20 and 10). Costed at
0.5 min per 3B F1 training and 165 s per 3B bench cell, 2.5x both for qwen7b (about 410 s
per cell). Within a priority the queue runs model by model (one load each), seed by seed.

- **Layer convention.** A probe's `l_star` is a hidden-state index; hidden index h is the
  output of decoder layer h - 1 (as `modeling.Probe.layer`), so an edit "at hidden h" is a
  forward hook on `get_layers(model)[h - 1]`. Keys and specs use the decoder layer
  (`F1@L25` = hidden 26; a multi-edit is `F1@L15.20.25`); sidecars also record
  `edit_hidden` and `read_hidden`. The session refuses a model whose probe locus or layer
  count differs from these tables.
- **Gate.** The gate is computed once per model from the base (un-intervened) model's
  probe scores at the probe locus (`gate.base_scores`, `run.Session._taus`), so an edit
  placed before the locus cannot shift it; the gate-health guard sees the same vector as
  for a probe-locus edit.
- **Report.** `--report` adds, per model, the λ x lr table (neutral pass, number of runs
  with pass < 0.30, directive joint-win, the paired anchor against task-only at the same
  lr), the collapse-preventing calibration rule (smallest λ in {0, 1, 3, 10}, at each lr,
  with mean neutral pass >= the model's base pass, next to the frozen joint-win-rule λ),
  and the E3 depth and multi-layer tables against the probe-locus reference. References
  are paired cells at the same seeds (priority 4 cells; E3r for qwen3b); if those are
  missing, the confirmatory block-4 (or block-1) cells are read from the main checkout,
  read-only, and labelled UNPAIRED (Welch).
- **Fewer seeds.** `--seeds-per-cell 3:6` (or `-SeedsPerCell 3:6`) runs the first 6 seeds
  of priority 3 instead of 12 (14.4 -> 7.2 GPU-hours); `N` alone applies to every selected
  priority. The default is unchanged.

```
.\run_next.ps1 -MaxHours 8 -Python python
.\run_next.ps1 -MaxHours 8 -Priority 1           # one priority only
.\run_next.ps1 -MaxHours 12 -Priority 4,5        # E2 then E3
.\run_next.ps1 -Priority 3 -SeedsPerCell 3:6     # the locus cells at 6 seeds
python -m actreg2.nextexp --dry-run --priority 4 5   # counts and GPU-hours, touches nothing
python -m actreg2.nextexp --status
python -m actreg2.nextexp --contamination        # CPU: real corpus vs bench v3
python -m actreg2.nextexp --report               # <OUT>\NEXT_RESULTS.md and .json
```

- **Isolation.** Output goes to `ACTREG2_OUT`, default `<repo>\runs_next`; a directory
  named `runs` is refused. Keys start with `nx__` / `nxbench__`, so nothing can collide with
  a confirmatory adapter or cell, and `analysis.parse_arm` ignores them. The queue reads
  `frozen/design.json` (τ, F2 loss scale) and never writes it. `--report` reads the core
  F2/F1 task-only cells from the main checkout's `runs\` (found via git, or `--core-out`)
  for the unpaired comparisons, only by opening existing files.
- **Interventions.** `LocusIntervention` (in `nextexp.py`) adds a free edit layer for the
  residual family and a layer subset for LoRA. L_align always reads the probe layer 25,
  so an edit at layer 5 is aligned through the downstream stream. With the edit at layer
  25, or LoRA on all layers, it builds exactly the confirmatory intervention, and the F1
  training is bit-identical (tested). It also takes `edit_layers` (priority 5): one
  independent rank-8 edit per listed layer, hooked on each layer's output; with only one
  of them non-zero it equals that single edit (tested). `trainer.train_one` takes an optional `make_iv`
  factory for this; it defaults to the confirmatory intervention.
- **Real corpus.** `assets/real/corpus_real_170pairs.parquet` is copied verbatim, with its
  SHA-256 in `assets/PROVENANCE_NEXT.json`; `PROVENANCE.json` is unchanged. Training uses
  the same prompt template and token budget as the synthetic corpus (truncation counts are
  recorded). Before training, every pair's `before_code` is compared with every bench task
  (exact match, a shared class name, normalized-token Jaccard ≥ 0.8), and overlapping pairs
  are excluded (`<OUT>\qwen3b\real_corpus_contamination.{json,md}`). On 2026-10-02 none of
  the 170 pairs overlapped (largest Jaccard 0.42; no shared class names).
- **Real-corpus gate.** R2/R4 first try the frozen τ (bisected on the synthetic corpus) and
  record the mean gate it achieves on the real pairs. If the gate-health guard refuses it,
  τ is re-bisected on the real corpus to 0.19 and that is recorded
  (`<OUT>\qwen3b\gate_real.json`, adapter sidecars, and the report).
- **Non-finite runs** are excluded and logged, with no replacement seed.
