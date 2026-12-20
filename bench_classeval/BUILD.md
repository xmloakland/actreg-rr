# ClassEval-derived Extract-Class bench (`classeval_extract_v1`)

A second, independent held-out task set for the configuration study, built from ClassEval
(Du et al. 2023, arXiv:2308.01861): 100 hand-written Python classes with unittest suites.
Built 2026-11-04 by `harness/actreg2/classeval_build.py` (merge logic in
`classeval_merge.py`), seed `20261104`. Nothing has been scored on the HELD-OUT split.

## Source

| Item | Value |
|---|---|
| Dataset | `FudanSELab/ClassEval` on Hugging Face, split `test` (100 rows) |
| Revision | `fef204b34e221f207f47904ee660bb920d4c5d1d` |
| File | `data/test-00000-of-00001-5c45fa6e45572491.parquet` |
| SHA-256 | `ac2f490a8fa0ca63d8b6d166821ca430a382dc04611209e2067a2714cc89df2a` (checked before every build and load) |
| Local copy | `<root>\bench_data\classeval\` (outside git) |
| Derived tasks | `<root>\bench_data\classeval\derived\classeval_extract_v1_tasks.json` (outside git; its SHA-256 and each task's source/test SHA-256 are in `manifest.json`) |

Downloaded with `huggingface_hub.hf_hub_download` pinned to the revision (the `datasets`
package is not used). Licence: see `LICENCE.md`.

## What a task is

The same contract as `harness/assets/exec_bench_v3_tasks.json`: `source` (the original,
low-cohesion class), `test` (a script appended to the candidate code; pass = exit code 0),
`entry` (the public class the tests use). Scoring is unchanged: `scoring.score_generation`
(test pass, primary-class LCOM4, whole-design mean LCOM4, joint = pass and mean LCOM4
strictly lower). LCOM4 is the vendored `assets/metric_lcom.py` (method-attribute graph,
self-calls connect methods, `__init__`/`__new__` excluded).

The ClassEval suite of a task is wrapped so it fits that contract: a prefix moves the run
into a fresh temporary directory (suites create files and SQLite databases), the class's own
import lines follow, then the suite (any `if __name__ == "__main__"` block removed), then a
runner that exits 0 only if every test passed and at least one ran.

## Two kinds of task

1. **Natural.** A ClassEval class whose own LCOM4 is at least 2, with its own suite.
2. **Merged.** Two ClassEval classes with LCOM4 = 1 fused into one class named `<A><B>`.
   The class holds A's members then B's; its constructor takes A's parameters then B's,
   each required parameter given the default `None`, and runs A's constructor body then
   B's. The suite is the union of both suites, adapted by an AST rewrite: every reference
   to `A` or `B` becomes `<A><B>`, and every constructor call becomes a keyword call
   (`A(x, y)` becomes `AB(a1=x, a2=y)`), so each side's tests build the merged class with
   only their own arguments. Two cohesive classes with no shared member give a merged
   LCOM4 of exactly 2, and the intended refactoring (extract one side) is known.

Each ClassEval class enters at most one task, so tasks share no code or tests.

### Choices that differ from the brief's sketch, and why

* **No renaming on collision.** The brief allowed renaming colliding methods or fields.
  ClassEval suites read and write fields and call methods by name on the instance
  (`account.balance = 1000`), and the same names occur on other objects in the same tests,
  so a rename cannot be carried into the tests safely. A pair with any shared member
  (method, class attribute, `self.` attribute), constructor parameter or test-class name is
  not merged; the class is offered to the next partner instead.
* **Only cohesive classes are merged.** Merging classes that are already LCOM4 >= 2 would
  give tasks whose ideal split is unknown and would reuse natural tasks; keeping the pools
  disjoint makes every class appear once.
* **Size cap and generation budget.** ClassEval classes are longer than v3's tasks (v3
  sources: median 134, max 261 Qwen2.5-Coder tokens). A task source may have at most
  **640** tokens, and the smoke generates up to **1024** new tokens (v3 uses 448), so a
  rewrite of the largest task fits. Prompts stay within the harness's 1024-token limit.
  The 10 tasks no longer than 261 tokens are flagged `size_matched` in the manifest, so a
  later design can also report the subset that matches v3's size. Alternative not taken:
  keep 448 new tokens and cap sources at 261, which leaves 10 natural and almost no
  merged tasks.

## Pairing and filters (in this order)

1. Every row: LCOM4 of `solution_code`. LCOM4 >= 2 goes to the natural pool, LCOM4 = 1 to
   the merge pool.
2. Natural: source at most 640 tokens; the original passes its suite **twice** in the
   sandbox (20 s timeout per run, the scorer's default), so flaky suites are dropped.
3. Merge pool: the module is imports plus one class with no bases or decorators, the class
   does not name itself, its constructor has no `*args`, `**kwargs`, positional-only or
   keyword-only parameters, the source is at most 640 tokens, and the class passes its own
   suite twice.
4. Pairing: the pool is sorted by ClassEval id and shuffled with the seed; each unpaired
   class is offered, in that order, to the later unpaired classes until a pair passes:
   no collision, merged source at most 640 tokens, merged LCOM4 >= 2, every test call
   rewritable, and the merged original passes the union suite twice.
5. Split: within each kind, ids are sorted and shuffled with the same seed; the first four
   of each kind form SMOKE, the rest HELD-OUT.

## Counts

| | Natural | Merged | Total |
|---|---|---|---|
| ClassEval classes considered | 27 (LCOM4 >= 2) | 73 (LCOM4 = 1) | 100 |
| Tasks kept | 23 | 26 (52 classes) | 49 |
| SMOKE split | 4 | 4 | 8 |
| HELD-OUT split | 19 | 22 | **41** |
| `size_matched` (<= 261 tokens) | 10 (1 smoke, 9 held-out) | 0 | 10 |

LCOM4 of the natural tasks: 2 (7 tasks), 3 (6), 4 (8), 6 (1), 7 (1); every merged task has
LCOM4 2. Median source length 280 tokens (natural) and 508.5 (merged); median 25 and 43
test methods per suite. Ten natural tasks are stateless utility classes (no component
touches a field: LCOM4 counts each self-contained method group), five have two or more
components that hold fields, and all merged tasks have two field-holding components; the
manifest records `stateful_components` per task so a later design can stratify on it. In
26 of the 49 tasks the suite reads or writes the class's fields directly (an approximate
name match), so an Extract Class that moves fields must keep them reachable from the
public class.

## Exclusions (25 of 100 ClassEval classes)

| Reason | Classes |
|---|---|
| Natural, original fails its own suite: needs `gensim` (not installed) | ClassEval_93 |
| Natural, original fails its own suite: timeout | ClassEval_48 |
| Natural, original fails its own suite: 11 errors in this environment | ClassEval_51 |
| Natural, source 734 tokens > 640 | ClassEval_57 |
| Cohesive, fails its own suite: needs `docx`, `openpyxl`, `gensim`, `PyPDF2` | ClassEval_34, 38, 44, 69 |
| Cohesive, fails its own suite: 1 failure in this environment | ClassEval_17 |
| Cohesive, longer than 640 tokens on its own | ClassEval_39, 58, 65, 97 |
| Cohesive, module has code besides imports and the class | ClassEval_52 |
| Cohesive, no partner passed the union suite: the failures are `TypeError`s from a `None` constructor default, because a constructor (this class's or the remaining partners') computes on its arguments, which breaks whenever the other side's tests build the merged class (a database path, a page size, a board size, a binary string) | ClassEval_10, 14, 15, 41, 60, 68, 77, 79, 92 |
| Cohesive, no partner without a member-name collision | ClassEval_54, 71 |

Per-class reasons are in `manifest.json` (`excluded_classeval`); the 293 rejected pair
attempts are in `<root>\bench_data\classeval\derived\pair_attempts.json`.

## Reproducing

```
cd harness
python -X utf8 -m actreg2.classeval_build     # needs the parquet above and the Qwen tokenizer
python -m pytest -q tests/test_classeval_build.py
```

The build is deterministic given the environment: the oracle verdicts depend on installed
packages (an environment with `gensim` or `docx` would admit more classes and change the
pairing). The manifest records the code commit the build ran on; the builder files were
uncommitted at that moment and are committed by the parent task.

## Rules for using the splits

* SMOKE: pipeline checks only, base models only (`classeval_smoke.py` refuses any other
  split).
* HELD-OUT: no model, base or adapted, has been run on it. A later frozen design will
  decide the adapters, prompts, generation budget, analysis and whether to report the
  size-matched subset, before anything is generated on it.

## Deviations

* **2026-11-04/05, smoke split scored with adapters (G1 dry run).** The rule above reserves the
  SMOKE split for base models. For the G1 confirmatory design (`runs_gap/classeval/DESIGN.md`) the
  parent task asked for a dry run of the adapter pipeline on the smoke split:
  `actreg2.gap_classeval_confirm --split smoke --subset timing` scored 16 stored adapter cells (plus
  8 base cells) on the 8 smoke tasks (log `runs_gap/classeval/dryrun_smoke/run.log`), and the
  Qwen-3B part was re-run with the tagged code (`--run-name smoke_tagged`). Pipeline checks and
  timing only: the values are not findings, are never pooled with the held-out split, and the
  HELD-OUT split was untouched until the design was committed and tagged
  (`classeval-confirm-design-v1`).

## Correction (2026-11-05)

Line 62 gives the v3 sources' median as 134 tokens. Re-measured with the Qwen2.5-Coder-3B-Instruct
tokenizer over all 66 v3 sources, the median is 130 (the two middle values are 126 and 134); the max,
261, is correct. The 36 test tasks have median 158, max 261. The cap of 640 is unaffected.
