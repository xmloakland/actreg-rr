# Licence note

**ClassEval** (Du et al. 2023, arXiv:2308.01861; `FudanSELab/ClassEval`). The project brief
records the data licence as **CC BY-NC 4.0**; the Hugging Face dataset card at revision
`fef204b34e221f207f47904ee660bb920d4c5d1d` declares `license: mit`. Until this is settled we
follow the stricter one (non-commercial, attribution):

* The ClassEval data and every file derived from it that contains its code or tests (the
  task sources, merged classes and adapted suites) stay **outside git**, in
  `<root>\bench_data\classeval\`.
* This repository holds only our code (`harness/actreg2/classeval_*.py`) and
  `manifest.json`, which lists task ids, the ClassEval ids each task came from, metrics and
  SHA-256 hashes, but no ClassEval code or tests.
* The smoke records `smoke/smoke_*.json` hold the model's rewrites of the smoke classes,
  which largely reproduce ClassEval code. Under the stricter licence they count as derived
  data: commit `smoke.md` and the log, and keep the JSON records out of git (or move
  them next to the data) unless the licence question is settled as MIT.
* Any paper or package that uses the tasks cites Du et al. 2023 and points to the dataset
  at the pinned revision, so others rebuild the tasks with `classeval_build.py`.

**HumanEval+** (EvalPlus; Liu et al. 2023; `evalplus/humanevalplus` at revision
`d32357cf319e50e9c8d8dab5ea876c72b0fd321b`): Apache-2.0 per its dataset card. The data
stays in `<root>\bench_data\evalplus\`; only our smoke results (which include model
completions, not the test data) are stored under `evalplus_smoke/`.

**Source check, 2026-11-05.** The README of github.com/FudanSELab/ClassEval states: "This
repository is under MIT license." and "But the data is distributes through CC BY-NC 4.0
license." (quoted verbatim, typo included). The stricter terms above therefore stand: CC BY-NC
4.0 for the data, so derived tasks and model outputs stay out of git.
