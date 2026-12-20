# SMOKE: HumanEval+ retention check, n = 20, one adapter (not a finding)

Run 2026-11-04 17:50-17:56, `python -X utf8 -m actreg2.evalplus_smoke` (from `harness/`), on
the RTX 3090. Log, with command, commit `278f077` (`evalplus_smoke.py` not yet committed),
environment and END `exit_code=0`: `evalplus_smoke_20261104_175026.log`. Records (raw and
truncated completions, verdicts): `evalplus_smoke_20261104_175026.json`.

* Data: `evalplus/humanevalplus` (HF), revision `d32357cf319e50e9c8d8dab5ea876c72b0fd321b`,
  `test.jsonl`, SHA-256 `908377f1daf28dcb36846db73a5662b2e05a9907407c2696c89ad9d3b0b04492`
  (checked at load), stored in `<root>\bench_data\evalplus\`. The first 20 problems
  (HumanEval/0 to /19), with the EvalPlus `plus` tests in each problem's `check`.
* Model: Qwen/Qwen2.5-Coder-3B-Instruct, revision `488639f1…` (the adapters' training
  revision), fp16, harness greedy decoding, raw completion of the problem prompt, 512 new
  tokens, cut at the standard stop sequences (`\ndef `, `\nclass `, `\nif __name__`,
  `\nprint(`, `\n#`, `\nassert `, `\n"""`, `` \n``` ``).
* Execution: prompt + completion + plus tests + `check(entry_point)` in a separate
  `python -I` process, in a fresh temporary directory, 60 s timeout; pass = exit code 0.
* Adapter (loaded read-only; nothing written next to it): the main study's plain one-layer
  edit, `runs/qwen3b/adapters/qwen3b__F1__task__nogate__lam0__lr0.001__s100.pt` (family F1,
  task objective, no gate, lr 1e-3, rank 8, edit at layer 25, seed 100, the first
  confirmatory seed). Its SHA-256 matched the `pt_sha256` stored in its `.json`.

## Result

| Arm | Pass |
|---|---|
| base | 20/20 |
| plain edit (s100) | 20/20 |

No discordant problems. The adapter is active: 13 of 20 truncated completions differ from
the base's (19 of 20 raw generations differ), and all still pass.

## Checks of the executor on the real problems

* The canonical solutions pass all 20 plus suites.
* A wrong completion (`return None`) fails all 20.
* Unit tests (`tests/test_evalplus_smoke.py`): a correct toy solution passes, a wrong one
  fails with `AssertionError`, a non-terminating one times out, stop-sequence truncation.

## Reading

Both arms are at the ceiling on these 20 easy problems, so the smoke shows only that the
pipeline works and that this adapter did not break simple code generation here. It cannot
show retention or loss: that needs all 164 problems (or MBPP+), several adapters and seeds,
and a design written beforehand.
