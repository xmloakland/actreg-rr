# SMOKE: ClassEval-derived bench, base model, smoke split (not a finding)

Run 2026-11-04 17:44-17:50, `python -X utf8 -m actreg2.classeval_smoke` (from `harness/`),
on the RTX 3090. Log, with command, commit `278f077` (the classeval files were not yet
committed), environment and END `exit_code=0`: `smoke_qwen3b_20261104_174423.log`.
Records (every generation, its score and its raw text): `smoke_qwen3b_20261104_174423.json`.

* Model: Qwen/Qwen2.5-Coder-3B-Instruct, revision `488639f1ff808d1d3d0ba301aef8c11461451ec5`
  (the revision the Study-2 adapters were trained on), fp16, the harness's pinned greedy
  decoding (checkpoint generation config, greedy forced). **Base model only; no adapter.**
* Prompts: the frozen neutral and directive templates of `exec_bench_v3` (`bench.load_prompts`).
* Generation budget: 1024 new tokens (v3 uses 448; see BUILD.md). Prompts at most 1024 tokens.
* Scoring: `scoring.score_generation`, unchanged (test pass, LCOM4, joint-win).
* Tasks: the 8 SMOKE tasks only (4 natural, 4 merged). The 41 HELD-OUT tasks were not
  loaded; `classeval_smoke.py` reads only the smoke split and refuses one that contains a
  held-out id.

## Sanity check of the tests

Each ORIGINAL (unrefactored) class against its suite, rerun at the start of the smoke:
**8 / 8 pass.** The neutral prompt, which mostly copies the class, also passes 7 of 8 (below),
so the suites accept code that keeps the class's behaviour.

## Results (n = 8 per prompt)

| Prompt | Tasks | Test pass | Joint-win | Parses | Mean LCOM4 reduction (scoreable) |
|---|---|---|---|---|---|
| neutral | all 8 | 7/8 (0.875) | 0/8 | 7/8 | 0.00 |
| neutral | natural 4 | 3/4 | 0/4 | 3/4 | 0.00 |
| neutral | merged 4 | 4/4 | 0/4 | 4/4 | 0.00 |
| directive | all 8 | 0/8 | 0/8 | 6/8 | 1.22 |
| directive | natural 4 | 0/4 | 0/4 | 2/4 | 2.25 |
| directive | merged 4 | 0/4 | 0/4 | 4/4 | 0.71 |

For reference, the same base model on v3's 36 test tasks (`runs_confirm/qwen3b/selected.json`):
neutral pass 0.611 and joint 0; directive pass 0.333 and joint 0.333.

## What the smoke shows

* The pipeline runs end to end: hash-checked load of the split, generation under the
  harness decoding, extraction, the sandboxed unittest suites, LCOM4 and joint-win.
* Under the neutral prompt the base model rewrites without splitting (LCOM4 unchanged in
  all 7 scoreable cases), as on v3.
* Under the directive prompt it does split (mean LCOM4 drops in every scoreable case) but
  breaks every suite. In 4 of 8 the public class named in the task is missing from the
  output (the model replaces it with the extracted classes); in one it keeps 2 of 7 public
  methods; in the others it changes the field layout the suites read (for example, a dict
  of lists becomes a dict of objects); one fails with `NameError: List` (the model dropped
  `from typing import List`). These are real behaviour breaks, not harness failures.
* So these tasks are harder than v3's for the base model under the directive prompt: the
  suites test fields and constructor signatures, not only method return values. A
  confirmatory design should expect a floor for the base model on directive pass and
  joint-win, and should decide in advance whether a pass rate near zero leaves the
  comparison informative.

## Points for the frozen design

1. **Run-on generation.** 12 of 16 generations reach the 1024-token budget, but in the
   parsed ones the code is complete and the model then keeps writing (repeated fences or
   repeated code). Reaching the budget is therefore not the same as a truncated answer;
   the record keeps `out_tokens` and `hit_max_new` for each generation.
2. **An inherited extraction quirk.** In 3 of 16 generations (`ce_nat_12` both prompts,
   `ce_nat_24` directive) the model writes unfenced code followed by stray fence markers
   (` ``` ``` ` ...). `codeutil.extract_code` (verbatim from paper 1) then matches the empty
   text between two fences, which parses, and returns an empty string, so the generation is
   scored unparseable although it contains a full class. The rule is frozen and applies to
   v3 too; this smoke only reports it. Whether v3 records contain the same pattern was not
   checked here.
3. The smoke split is 8 tasks; its rates say nothing about the held-out split.
