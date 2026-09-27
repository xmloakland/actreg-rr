# AMENDMENT A1 — to the frozen P3 / ActReg protocol documents

| field | value |
|---|---|
| **Amendment number** | **A1** (first formal amendment; see §2 for the earlier informal disclosure) |
| **Date filed** | **2026-09-20** |
| **Branch** | `research/activation-engineering-agent-systems` |
| **Documents amended** | `PREREG_CONFIRMATORY.md` (frozen 2026-07-14, commit `8502634`), `PROTOCOL_P3_activation_regularized_ft.md` (2026-07-10), `exec_bench_v3_spec.md` (frozen 2026-08-21) |
| **Documents NOT amended** | `exec_bench_v3_tasks.json` — the frozen bench itself is untouched and remains the single source of truth for tasks, tests and prompt strings |
| **Author of record** | Xuemei Li (principal investigator / doctoral candidate), `xuemeili@oakland.edu` |
| **Prepared by** | The 2026-09-20 line-by-line code-audit agents (two independent audits: training pipeline and evaluation pipeline) and the subsequent fix agent, working under the author's standing instruction to audit before reporting. Two protocol decisions were taken while the author was unavailable and are flagged in **§9** for explicit ratification or reversal. |
| **Status of the amended measurements** | **Re-runs not yet executed.** This amendment is filed *before* any post-fix number has been produced or seen. |

### Summary

A line-by-line audit of the ActReg training and evaluation pipeline, conducted on
2026-09-20 and documented in
`confirmatory/diagnostics/code_audit/CODE_AUDIT_TRAINING.md` and
`confirmatory/diagnostics/code_audit/CODE_AUDIT_EVAL.md`, found ten defects in which the
executed code did not implement the frozen protocol, plus a set of further defects that
are real but were not repaired. The most consequential are: (i) greedy decoding silently
inherited each checkpoint's `repetition_penalty` (Qwen-3B 1.05, Qwen-7B 1.10,
StarCoder2-3B 1.00, Granite-3B 1.00), so the four-model comparison was substantially a
comparison of an uncontrolled decoding parameter; (ii) the exploratory harness used a
"neutral" prompt one word different from the frozen bench's (`Python class` vs
`Python code`), which accounts for the entire ~0.20 disagreement between the two
harnesses on the same 30 tasks; (iii) the fine-tuning target carried no EOS token, so no
fine-tuned arm was ever taught to stop; (iv) `sklearn.roc_curve`'s `+inf` sentinel
threshold was accepted as a fitted gate threshold on 2 of the 4 confirmatory models,
making the "probe-gated" arm an unconditional always-on regulariser there; and (v) the
pre-registered pooled Holm family silently ran at m = 4 instead of m = 5 because H3 was
dropped. The fixes have been applied to the code; the frozen documents no longer describe
that code, which is what this amendment records. **§4** lists what can no longer be
reported from pre-fix data — including the published anchor `A3 0.80 > A5 0.40 > A4 0.078`,
the four-model base-pass table, the edit-similarity column, and every non-`qwen3b` A2
cell. **§5** lists, with equal specificity, what the audit checked and found sound, so
that the scope of the retraction is not overstated. **§7** confirms that hypotheses H1–H5
are unchanged in content, and **§10** lists five known defects that were deliberately
*not* fixed, with what a corrected experiment would require in each case.

---

## 1. Scope of this amendment

This amendment changes:

* **How measurements are produced** — decoding policy, prompt string, training target,
  calibration guards, cohesion aggregation rule, edit-similarity computation, and
  per-generation instrumentation.
* **How one pre-registered statistic is computed** — the pooled Holm family membership
  (§3, change 5).
* **Which stored results may be reported** (§4) and which analysis conventions apply to
  the re-run (§8).

This amendment does **not** change:

* the hypotheses H1–H5 (§7);
* the primary outcome definition (`joint` = behaviour-test pass ∧ whole-design mean-LCOM4
  strictly improves), the metric-validity rules, the exclusion rule, or the seed count in
  `PREREG_CONFIRMATORY.md` §§1, 5;
* `exec_bench_v3_tasks.json` — no task, test, entry name or prompt string in the frozen
  bench was edited. Where the code and the frozen JSON disagreed, the **JSON was treated
  as the authority and the code was changed** (§3, change 2).

---

## 2. Why an amendment is needed

An internal audit found defects in the executed code that make certain pre-registered
measurements **invalid** — not merely noisy or imprecise, but produced under a condition
other than the one the protocol specifies. `PREREG_CONFIRMATORY.md` §5 requires that
"any deviation from this document is listed in a *Deviations* subsection of the paper",
and `exec_bench_v3_spec.md` §Status requires the same for any post-freeze change to a
task, prompt or validity rule. Several of the items in §3 are exactly such deviations,
and two of them (§9) are changes to the protocol itself rather than corrections of code
that failed to implement it. This document is the record.

**This amendment is filed before the re-runs, not after seeing their results.** At the
time of writing, no adapter has been retrained under the corrected objective and no
generation has been produced under the corrected decoding policy. The re-run priority
order (§6), the analysis conventions (§8) and the hypothesis statements (§7) are
therefore fixed in advance of the data they will be applied to. The only post-fix numbers
that exist are the *re-scoring* deltas in
`confirmatory/diagnostics/code_audit/recompute_auditfix.json`, which re-apply the three
scoring fixes to the already-stored generation text without any new generation; they are
quoted in §3 and §4 so that the size of the scoring-side correction is on the record
before the generation-side re-run happens.

**This is the second such disclosure, not the first.** The first confirmatory execution
(2026-09-07/08) was already voided by a distinct bug, documented in
`confirmatory/diagnostics/gate_collapse_evidence.json` and quarantined under
`confirmatory/quarantine/gate_collapse_20260908_224109/`. In that failure,
`phase_calib.refit_tau` fitted τ on **raw** before/after code activations while
`precompute_gates` scored the **prompt-wrapped** input, so the re-fitted τ landed below
the low tail of the applied score distribution on all four models
(qwen3b −14.24 vs a frozen 2.73; qwen7b −9.60 vs 4.44; sc2_3b −5.81 vs 2.38; granite3b
−5.60 vs 5.14) and `g = σ(10·(τ − s))` underflowed to ~0 everywhere. With `g ≡ 0` the
term `λ·g·L_align` contributed nothing, so A3, A4 and A5 optimised an identical objective
and trained to bit-identical adapters (qwen3b/qwen7b final loss identical to 16
significant digits; 0 field differences across 66 tasks × 6 fields × 3 seeds × 2 prompts).
H3 was VOID; H1, H2, H4 and H5 were mislabelled as ActReg when they measured task-only
ReFT SFT.

The present amendment is therefore the **second** occasion on which an executed
confirmatory surface has had to be withdrawn. Both failures share a root pattern —
a quantity estimated on one activation or token distribution and applied to another,
with no guard that would notice — and §3 records the guards that now exist so that a
third occurrence fails loudly instead of silently. Two of the fixes below (change 4's
`CalibrationError`/`GateCollapseError` and change 11's prompt-wrapped CAA direction) are
direct generalisations of the 2026-09-08 fix to the places the same bug had also occurred.

---

## 3. Per-change record

Notation: audit finding IDs are as used in the fix commentary — `E-*` = evaluation audit,
`T-*` = training audit; the audit documents' own numbering is given in parentheses where
it differs. Every change is present in the working tree; each touched file retains its
pre-fix state as `<file>.preauditfix-bak` for diffing.

### 3.1 Changes that alter measured values

| # | Change | What the protocol said | What the code actually did | What it now does | Justification |
|---|---|---|---|---|---|
| **1** | **Generation config / `repetition_penalty`** (`E-C1`, eval audit C1) · `p3_exp/common.py` `GREEDY_SPEC`, `greedy_config`, `resolved_generation_config` | `PROTOCOL_P3` §4/§6 and both harnesses describe deterministic greedy decoding, identical across models; no decoding parameter other than the token budget is a free parameter. | `model.generate(**enc, max_new_tokens=…, do_sample=False, pad_token_id=…)`. `do_sample=False` does **not** disable `RepetitionPenaltyLogitsProcessor`: transformers appends it whenever `repetition_penalty ≠ 1.0`, independent of decoding strategy. Every unset knob fell through to the checkpoint's `generation_config`: **Qwen-3B 1.05, Qwen-7B 1.10, StarCoder2-3B 1.00, Granite-3B 1.00**. The penalty suppresses re-emitting the input's identifiers — exactly the behaviour ("keep the public class name and method signatures") the bench rewards. The parameter was never passed, never logged and never reported, and it differs along precisely the axis being compared. | A fully-specified `GenerationConfig` is built from HF defaults (not from the checkpoint) with every decoding knob pinned, `repetition_penalty = 1.0`; only `eos/bos/pad` token ids are taken from the checkpoint. `greedy_config` **raises** `RuntimeError("DECODING POLICY LEAK")` if a checkpoint sets any decoding parameter the spec does not pin. `resolved_generation_config()` records the realised policy, including the overridden checkpoint penalty, in every results file. | The rank order of A0-neutral pass (granite 1.000 > sc2 0.758 > qwen3b 0.591 > qwen7b 0.197) is **monotone in the penalty** (1.00, 1.00, 1.05, 1.10). GPU isolation on the real models (`eval/d12`, `d13`) shows qwen7b base pass **0.200 → 0.567** at penalty 1.00 with the prompt held fixed, and qwen7b's 0.200 is exactly reproduced at 1.10. A cross-model comparison confounded with an unlogged decoding parameter is not a model comparison. |
| **2** | **Canonical prompt wording** (`E-C2`, eval audit C3) · `p3_exp/common.py` `PROMPT_NEUTRAL`, `_assert_canonical_prompts()` | `PREREG_CONFIRMATORY.md` §4 and `exec_bench_v3_spec.md` §3 freeze the neutral prompt as `"# Rewrite the following Python code.\n{code}\n# Rewritten version:\n"`, replacing the exploratory `class` wording; `bench_v3.load_prompts()` refuses the word "class" and the frozen self-check asserts it. | Two different strings both labelled "neutral" coexisted: `p3_exp/common.PROMPT_NEUTRAL` used `Python **class**`, the frozen JSON used `Python **code**`. The exploratory harness formatted the former, the confirmatory harness the latter, and numbers from both were quoted side by side. | `common.PROMPT_NEUTRAL` is declared to **be** the frozen wording (`code`); `_assert_canonical_prompts()` loads `exec_bench_v3_tasks.json` and exits with `PROMPT DIVERGENCE` if the constants ever drift from it. The frozen JSON is never edited. Both harnesses now format one identical string. The directive prompt was already byte-identical and is unchanged. | The one word is **the entire ~0.20 harness disagreement**: 12/30 qwen3b tasks flip, only 6/30 generations are byte-identical between the wordings, and `d12` reproduces both published values from one process by toggling it. Batch composition and left-padding are ruled out as confounds (byte-identical generations 30/30 for qwen7b/sc2/granite, 29/30 qwen3b, under the byte-identical directive prompt at different bench sizes). See §9(a): the choice of which wording is canonical is a protocol decision, not a bug fix. |
| **3** | **EOS in the training target** (`T-M1`) · `p3_exp/train.py` `TARGET_EOS`, `build_examples` | `PROTOCOL_P3` §4 specifies target-span budgeting and a language-modelling loss on the gold refactored span; it does not state whether the span terminates. | All four tokenizers have `add_bos_token = add_eos_token = False`, and the target was `tok(after, truncation=True, max_length=tgt_budget)["input_ids"]` with nothing appended. The gold span therefore ended **mid-stream** and no fine-tuned arm was ever taught to stop. Greedy generation at `GEN = 448` had to ramble past the refactored class, and everything downstream depended on `extract_code` salvaging it. | The target ends with `tok.eos_token_id` and that token carries a loss term; the target budget is reduced by one to make room. `P3_TARGET_EOS=0` reproduces the old objective exactly. | This is a **change to the training objective**, so adapters trained before it are not comparable to adapters trained after it, and every A3/A4/A5 cell must be retrained. It is nonetheless necessary: a model that has memorised the 90-pair corpus (T-M2) keeps emitting further memorised classes past the class it should have stopped at, which is the observed A4 failure signature (up to **63 of 66** A4 generations at seed 2 contain the generator's `class _<Name>_P<i>` facade template; A3 and A5 essentially never do), and it interacts directly with the token-cap truncation in change 10. See §9(b): this is a protocol decision, not a bug fix. |
| **4** | **τ degeneracy now raises** (`T-C3`, and training-audit `m4`) · `confirmatory/run_confirmatory.py` `youden()`, `probe_auc()`, `CalibrationError`; `p3_exp/train.py` `assert_gate_healthy` | `PROTOCOL_P3` §4 defines `g(x) = σ(κ(τ − s(x)))` with τ the Youden point of the Stage-0 probe ROC, "fires softly only when the input looks high-coupling"; `PREREG_CONFIRMATORY.md` §4 allows τ to be re-fit per model on a disjoint dev split. | `youden()` was `thr[argmax(tpr − fpr)]` over the raw `roc_curve` output. `sklearn ≥ 1.3` (this env: 1.9.0) **prepends a sentinel** `thr[0] = +inf` at the `(fpr=0, tpr=0)` corner where J = 0. If the frozen probe has no threshold with J > 0 on the prompt-wrapped dev distribution, `argmax` returns index 0 and the function returns `+inf`, which was written verbatim into `calibration.json` as a fitted protocol parameter and gave `g = σ(κ(∞ − s)) = 1.0` for every pair. Realised: `qwen3b τ = 3.874` (gate mean 0.927, sd 0.203), **`qwen7b τ = inf`** (gate mean 1.000, sd 0.000), **`sc2_3b τ = inf`** (gate mean 1.000, sd 0.000), `granite3b τ = −2.226` (gate mean 0.870, sd 0.221). The guard did not catch it: `assert_gate_healthy`'s constant-gate branch read `if std < GATE_MIN_STD **and** mean < GATE_INERT_MEAN`, which the preceding inert-gate `raise` makes **unreachable**, so `g ≡ 1` produced only a WARNING and training proceeded. | `youden()` drops non-finite thresholds, **raises `CalibrationError`** if `max(tpr − fpr) ≤ 0` (the probe does not transfer to the gate's distribution — itself a reportable finding), and additionally requires τ to be finite and inside the observed score range. `probe_auc()` records the probe's AUC on the distribution τ is fitted against, next to τ. `assert_gate_healthy`'s constant-gate check is now `std < GATE_MIN_STD **or** mean < GATE_INERT_MEAN` and **raises** `GateCollapseError` on a zero-variance gate regardless of its mean. | This is the mirror image of the 2026-09-08 gate collapse (§2): there `g ≡ 0`, here `g ≡ 1`. For qwen7b and sc2_3b the confirmatory A3 arm was **not a gated policy at all** but an unconditional always-on activation regulariser, while `calibration.json` recorded a fitted τ. Every "probe-gated", "fires only when the input looks high-coupling" or "the gate is the fix" claim is false for half the confirmatory models, and H3 for those models compared always-on real direction vs always-on sham. |
| **5** | **H3 restored to the pooled Holm family (m = 4 → m = 5)** (`E-M4`, eval audit M4) · `confirmatory/analyze_confirmatory.py` `_h3_diffs`, `fixed_effects` | `PREREG_CONFIRMATORY.md` §3: "Holm correction within the family {H1..H5} per model", with a pre-registered fixed-effects summary across the four models (`exec_bench_v3_spec.md` §7). | H3 is a conjunction of two contrasts, so `hyp["H3"]["diffs"]` was hard-coded empty; `fixed_effects` hit `if not d: continue` and silently dropped it. The shipped `confirmatory_analysis.json` has `fixed_effects` keys `['H1','H2','H4','H5']` — **pooled family size m = 4, not the pre-registered 5** — so every pooled `p_holm` was *less conservative than pre-registered*, in the direction that makes H1/H2/H4/H5 easier to reject. | Both sub-contrast difference vectors (`vs_task_only_A4`, `vs_sham_A5`) are carried through; each is pooled across models; the pooled H3 p-value is the **intersection–union** `max` of the two pooled one-sided p-values, and the reported CI is that of the **binding (minimum-mean)** sub-contrast rather than a coordinate-wise `min` of the two CIs (which also fixes eval-audit `m7`). Family size is 5 again. | A pre-registered hypothesis had no pooled result and the correction ran at the wrong family size. On the shipped (now voided) numbers this changed nothing material — pooled H1 p = 5.4e−34, H2 p = 7.2e−14, H4 p = 0.43, H5 p = 1 — but it is a protocol deviation a reviewer would find, and the re-run must not repeat it. |
| **6** | **A2 α per-model calibration** (`E-M5`, eval audit M7) · `p3_exp/replicate_model.ps1`, `p3_exp/factorial_eval.py` α guard | `PROTOCOL_P3` §5 defines A2 as inference steering `h + α·d` at ℓ\* with an α-sweep; `PREREG_CONFIRMATORY.md` §4 permits per-model calibration on disjoint dev splits only. | `replicate_model.ps1:27` did `Copy-Item "$feas\results\stage1_results.json" "$feas\results_$Tag\"`, i.e. it copied **qwen3b's** stage-1 calibration into every other model's results directory. `factorial_eval.py` reads `A2_alpha` from that file, so all four `factorial_results_v2.json` carry `"alpha": 12.0`. The steering arm for qwen7b, StarCoder2 and Granite therefore ran at a step size tuned on a different model, at a different ℓ\*, against a different residual-stream norm. | The `Copy-Item` is deleted; `replicate_model.ps1` **throws** if the model has no stage-1 calibration of its own, and `factorial_eval.py` refuses (or, in an explicitly-flagged fallback, warns) on an α that was not swept on this model. Non-deletable historical data is marked in place by `results_q7b/README_INVALID_A2.md`, `results_sc2/README_INVALID_A2.md`, `results_granite/README_INVALID_A2.md`. | Only the qwen3b A2 cells had a legitimately selected α, so the paper's claim that "steering fails under both prompts" is unsupported for three of the four models. (The **confirmatory** harness already swept α per model in `phase_calib`, so `confirmatory/results/<model>/exec_cells.json` A2 cells are not affected by this defect — though they are affected by changes 1 and 2.) |
| **7** | **Method-less classes excluded from cohesion** (`E-M3`, eval audit M2) · `p3_exp/common.py` `lcom4_per_class`, `class_counts` | `PREREG_CONFIRMATORY.md` §1 makes generations that are empty, unparseable, or contain **zero class definitions** UNSCOREABLE, to block the "no classes = perfect cohesion" reward hack. | The guard covers *zero* classes, not *zero-method* classes. `metric_lcom._score_class` returns `lcom4 = 0` when a class has no methods after the `exclude_init=True` filter, and those zeros were averaged into `lcom4_mean`. Emitting empty, attribute-only or constructor-only stub classes therefore **lowered mean LCOM4 for free**. Worst case measured: granite3b `A1\|directive` contained **105** such stubs across 40/66 records and its `mean_red` was inflated **2.3×**, `+1.438 → +0.616`. | A class with no scoreable method is *unmeasurable*, not "perfectly cohesive", and is excluded from the aggregate — identically on the before and the after side. A generation containing only method-less classes returns `[]`, which the existing scorers already treat as UNSCOREABLE. `class_counts()` records `n_classes_all / n_classes_scored / n_classes_methodless / n_classes_nested` per generation so the exclusion is auditable. | Re-scoring the 88 stored confirmatory cells (`recompute_auditfix.json`; generation text unchanged, scoring fixes only) drops **634 stub classes** in total and moves `mean_red` by mean **−0.068** (median −0.025, worst **−0.822** on granite3b `A1\|directive`); 27 of 88 cells move by ≥ 0.05 and 13 are unchanged. 35 records in 15 cells change scoreability. The bias is always **upward** in the pre-fix data and is arm-dependent, so it distorts contrasts rather than shifting a common level. |
| **8** | **Entry-class `prim_red`** (`E-M6`, eval audit M3) · `p3_exp/common.py` `lcom4(code, entry=…)`; both scorers pass `task["entry"]` | `exec_bench_v3_spec.md` §2 defines the task's `entry` class and its public method signatures as the stable public API. | `metric_lcom` picked `primary = max(scored, key=n_methods)`; `max` returns the **first** maximum and `ast.walk` yields classes in emission order, so the "primary class" of a multi-class generation was decided by which class the model happened to print first among ties. Measured: primary ≠ entry class in **14–27 %** of multi-class generations (sc2_3b `A3\|directive` s0: 16/60 = 27 %), and decided by a tie in up to **49 of 55** of the rest (sc2_3b `A0\|neutral`). | `lcom4(code, entry=…)` scores the class whose `name == entry` when the caller knows it and that class has ≥ 1 scoreable method; otherwise the method-bearing class with the most methods, ties broken by `(n_attributes desc, name asc)` — both print-order independent. Both harnesses pass the frozen task's `entry`. | `prim_red` was comparing two different classes in a substantial minority of records. It is not used in any reported hypothesis (H1–H5 use `joint`/`test_pass`) and the paper reports `mean_red`, so no published headline depended on it — but **361 records across 56 of 88 cells change their `prim_red`** under the corrected rule, so the stored column is not usable. |
| **9** | **`edit_sim` autojunk** (eval audit `m1`) · `p3_exp/common.py` `edit_sim`, used by both scorers | The protocol reports "edit similarity" / diff-minimality as a secondary outcome (`PREREG_CONFIRMATORY.md` §1). | `SequenceMatcher(None, a, b)` defaults to `autojunk=True`, which for `len(b) ≥ 200` treats any character occurring in > 1 % of `b` as junk — for Python source that is spaces, newlines and common letters. Additionally, `task["source"]` retains the leading newline of its triple-quoted literal while `gen` is stripped. Measured on n = 264 stored directive-prompt records: stored mean **0.4576** with autojunk vs **0.5711** without (mean \|Δ\| 0.116, max 0.706). | `SequenceMatcher(None, a.strip(), b.strip(), autojunk=False)`. | Every reported edit-similarity value is systematically **too low**. Re-scoring the 88 stored cells moves `diff_sim` by mean **+0.117** (median +0.123, range +0.000 to +0.252) — the correction is of the same order as the between-arm differences the column is used to argue about. The no-op label (`sim > 0.9`) is **unaffected**: 0/264 records flip, so no no-op-rate claim changes on this account. |
| **10** | **`hit_cap` instrumentation** (`E-M2`, eval audit M1) · `p3_exp/common.py` `generate_batch_meta`, `INH_GEN_*` now env-configurable, `hit_cap`/`n_new_tokens`/`gen_max_new` in every record | `PROTOCOL_P3` §6 and both harnesses fix a token budget (`GEN_EXEC = 448`, `GEN_CORPUS = 512`, `GEN_TRAJ = 320`) and score the resulting generation. Nothing in the protocol states what a truncated completion means. | Neither harness recorded whether a completion hit the cap. A cut-off completion was handed to `extract_code`, which silently drops the unparseable trailing block, and the resulting `NameError`/`AttributeError` was scored as a behaviour-test failure **indistinguishable from a genuine semantic break**. Pooled over 5 808 confirmatory exec generations, the *extracted* code (a lower bound on the raw completion) is ≥ 430 of 448 tokens in **762 = 13.1 %** of cases; `P(pass \| at cap) = 0.156` vs `P(pass \| not at cap) = 0.524`. The rate is strongly cell-dependent, 0.000 (qwen7b `A4\|neutral`) to **0.364** (sc2_3b `A4\|neutral` and `A5\|neutral`). | Every generation carries `hit_cap`, `n_new_tokens` and `gen_max_new`; the caps are env-configurable (`P3_GEN_EXEC`, `P3_GEN_CORPUS`, `P3_GEN_TRAJ`) and **default to the inherited frozen values**, so the protocol's budget is unchanged unless explicitly overridden. `analyze_confirmatory` carries `hit_cap` through to the per-cell keys. | Arms and prompts that actually split classes produce longer output and were therefore systematically penalised. The clearest case is sc2_3b H3 (+0.157, p = 0.0037, reject = True), where 36 % of the A4-neutral comparison cell is truncated — part of that margin is a length-budget artifact biased *in favour of* H3. The instrumentation is what makes the pre-specified sensitivity arm in §8 possible; the decision whether to raise the cap is deferred to the author (§6, P6). |
| **11** | *(additional; not in the summary list but it changes measured A2 values)* **CAA direction estimated on prompt-wrapped activations** (`T-M9`) · `p3_exp/common.py` `compute_caa_direction(..., prompt_template=…)` | `PROTOCOL_P3` §5: A2 = inference steering `h + α·d` at ℓ\*, with `d` the canonical CAA mean-activation difference. | `d` was estimated from last-token activations of the **raw** `before_code`/`after_code` strings, but `caa_hook` fires during generation on the **prompt-wrapped** input — the same raw-vs-prompt-wrapped distribution mismatch that caused the 2026-09-08 gate collapse and was fixed there but not here. The steering direction was estimated somewhere the hook never operates. | `d` is estimated on `prompt_template.format(code=…)` activations, defaulting to the canonical neutral prompt (the condition in which steering is the only intervention); callers steering under the directive prompt pass that template. | Affects arm A2 in the α sweep and in every reported exec/corpus cell. This is a **protocol change**: A2 cells produced before this fix are not comparable to ones after it. |

### 3.2 Instrumentation added (no change to any measured value)

These record statistics the audit showed to be decisive but which were never captured.
They do not alter any outcome; they make a subsequent run's validity checkable rather
than assumed. Each corresponds to an **open** defect in §10.

| statistic | file | what it makes visible |
|---|---|---|
| `gate_validity`: `spearman(g, lcom4_before)`, gated/ungated mean LCOM4, number of distinct LCOM4 values | `train.py::gate_validity` (warns, never blocks) | whether the gate fires on coupled inputs at all (`T-C5`) |
| `dose`: `l_align_step0`, `reg_term_step0`, `reg_dose_sum`, `reg_dose_sum_first20`, `reg_step_below_1pct_of_step0`, `reg_steps_with_nonzero_term`, `gate_fired_frac` | `train.py` saturation record | the realised regulariser dose A3 and A5 would have to be matched on (`T-C1`), and how long the term is active (`T-C4`) |
| `template_leak` per generation | `common.py::train_template_leak`, both scorers | training-corpus template memorisation replayed at inference (`T-M2`) |
| `n_classes_all` / `n_classes_scored` / `n_classes_methodless` / `n_classes_nested` | `common.py::class_counts` | how much of the cohesion aggregate rests on excluded stubs (change 7) and the 1.58 % nested-class rate (eval `m5`, unfixed) |
| `probe_auc` alongside τ | `run_confirmatory.py::probe_auc` | whether the frozen probe transfers to the distribution the gate is applied to (`T-C3` fix (c)) |
| `resolved_generation_config()` written into every results file | `common.py` | the decoding policy actually used (change 1) |

### 3.3 Verification

`confirmatory/diagnostics/code_audit/verify_auditfix.py` (CPU-only, exits non-zero on any
failure) asserts each fix independently: `V-EC1` the effective `LogitsProcessorList`
carries no `RepetitionPenaltyLogitsProcessor` for any of the four study checkpoints'
generation configs; `V-EC2` `common.py`'s prompts are the frozen bench wording and both
harnesses format an identical string; `V-TC3` `youden()` rejects a non-finite or
out-of-range τ and `assert_gate_healthy` refuses a constant gate regardless of mean;
`V-EM3`, `V-EM6`, `V-m1`, `V-TM1`, `V-EM2`, `V-TM9` as described above.
`recompute_auditfix.py` re-applies the *scoring-only* fixes (`E-M3`, `E-M6`, `m1`) to the
stored generation text and writes the per-cell deltas to `recompute_auditfix.json`,
without modifying any results file; this deliberately isolates the scoring correction
from the decoding and prompt corrections, which cannot be recomputed and require
re-generation.

---

## 4. What is invalidated

Nothing has been deleted. Superseded artifacts are marked in place
(`results_*/README_INVALID_A2.md`,
`confirmatory/diagnostics/gate_sweep/archive_prefix_20260920/README.md`) or quarantined
(`confirmatory/quarantine/gate_collapse_20260908_224109/`). "Invalidated" below means
**may not be reported, quoted, plotted, or compared against a post-fix number**.

### 4.1 Named results and claims

1. **The published anchor `A3 0.80 > A5 0.40 > A4 0.078`** (gate_sweep positive control /
   `results/train_manifest_bp.json` lineage; project memory records it as the headline
   "correctness anchor"). Invalidated on four independent grounds: it was produced under
   the old `class` neutral prompt (change 2); under qwen3b's checkpoint
   `repetition_penalty = 1.05` (change 1); by adapters trained without target EOS
   (change 3); and it is a **marginal `pass`** comparison, which the audit shows is to
   first order a copy-rate proxy (≈ 60 % of A3's marginal pass is contributed by
   generations that do not refactor: no-op rate 0.495 × `P(pass | no-op)` 0.973 = 0.482 of
   0.807). It is additionally a **3-seed draw from a very wide distribution**: over 10
   seeds A3 ranges 0.433–0.967 (mean 0.753 vs the 3-seed 0.822), A5 0.503 vs 0.411,
   A4 0.120 vs 0.078, and `P(a random 3-seed draw shows A3 ≤ A5) = 0.092`.
2. **The four-model base-pass table** — `granite3b 1.000 / sc2_3b 0.758 / qwen3b 0.591 /
   qwen7b 0.197` (A0, neutral, 66 tasks) and every cross-model claim derived from it,
   including "steering fails under both prompts" and any oracle-floor-vs-base contrast.
   The rank order is monotone in the uncontrolled `repetition_penalty`; removing it raises
   qwen7b base pass to 0.567–0.667. **qwen7b's 0.20 specifically** is an artifact.
3. **The edit-similarity column** everywhere it appears (paper `tab:factorial`
   0.71 / 0.78 / 0.29, and every `diff_sim` value in every results file). Systematically
   too low by ≈ 0.117 on average (up to +0.252 per cell on re-scoring), for the reason in
   change 9.
4. **Every non-`qwen3b` A2 cell** in the cross-model factorial (`results_q7b/`,
   `results_sc2/`, `results_granite/` `factorial_results_v2.json`) and every contrast
   against them: α = 12.0 was copied from qwen3b, not calibrated. (The `qwen3b` A2 cells
   are invalid for the *other* reasons below, not for this one.)
5. **All four `factorial_results_v2.json` in their entirety**, and everything derived from
   them — paper `tab:factorial`, the "neutral column" argument, the prompt × FT
   interaction estimate as currently computed — because every cell was produced under the
   pre-fix decoding config (change 1) and the pre-fix neutral wording (change 2), by
   adapters trained without EOS (change 3), and scored with the pre-fix cohesion,
   `prim_red` and `edit_sim` rules (changes 7–9).
6. **All confirmatory exec, trajectory and corpus cells**
   (`confirmatory/results/<model>/exec_cells.json`, `corpus_cells.json`, the trajectory
   outputs, and the 5 808 cached generations) for the same reasons, plus change 11 for the
   A2 cells. All 88 cells re-scored in `recompute_auditfix.json` are affected on the
   scoring side alone.
7. **The pooled `p_holm` values in `confirmatory_analysis.json`** — computed at family
   size m = 4 instead of the pre-registered m = 5, and with no pooled H3 at all.
8. **`granite3b mean_red` for `A1|directive` (+1.438)** and anything derived from it,
   including per-model H4 for granite and the pooled fixed-effects H4: 105 zero-LCOM4 stub
   classes; corrected value ≈ **+0.616**.
9. **sc2_3b H3 (+0.157, p = 0.0037, reject = True)**: 36 % of the A4-neutral comparison
   cell is truncated at the token cap, with `P(pass | at cap)` between 0.000 and 0.125 in
   that cell, so part of the margin is a length-budget artifact biased in favour of H3.
10. **`prim_red` wherever it appears** (361 records across 56 of 88 cells change under the
    corrected entry-class rule).
11. **Every "probe-gated policy" claim for `qwen7b` and `sc2_3b`**: those runs had
    `τ = +inf`, `g ≡ 1.000` (sd 0.000) — an unconditional always-on regulariser recorded
    as a fitted protocol parameter. For those two models, H3 as executed compared
    "always-on real direction" vs "always-on sham". The gate's advertised semantics were
    instantiated on **no** model in the study: on qwen3b the frozen τ selects 16/90
    training pairs whose mean `lcom4_before` (2.31) is *lower* than the ungated 74's
    (2.38), with `spearman(probe score, lcom4_before) = −0.093, p = 0.385` (see §10).
12. **The probe-coupling dissociation `A3 +23.57 / A4 +0.32 / A5 +0.66`**
    (`results/probe_coupling.json`), recorded in project memory as the mechanistic
    evidence for ActReg. Invalidated here because it was computed on pre-EOS adapters; it
    is *separately* unsound for the reason in §10.1, which no re-run will repair.
13. **The λ\*/α\* selections in `calibration.json`** (qwen3b λ\* = 0.3 chosen on **2/24**
    dev joint-wins vs 0/24; qwen7b λ\* = 3.0 on **3/24**; qwen3b α\* = 12 decided entirely
    by the continuous `mean_red` tie-break because every dev joint was 0, with no warning
    fired). These must be re-derived, and the degenerate-sweep case must be flagged rather
    than silently resolved (see §6, P1, and §10.6).
14. **The pre-audit gate_sweep surface in its entirety** — `results.jsonl`, the 208 cached
    eval record sets, and the 200 trained `.pt` adapters, now under
    `confirmatory/diagnostics/gate_sweep/archive_prefix_20260920/`, together with the
    parent directory's pre-audit `RESULTS.md`, `results.json`,
    `reproduction_check.json`, `dose_response.png` and sweep logs. This includes the
    gate-rate dose-response figure.
15. **Any comparison of an exploratory number with a confirmatory number**, in either
    direction, until both surfaces have been re-run under the single canonical prompt and
    the single pinned decoding policy.

### 4.2 Two claims that were *already* void before this amendment

Restated here so that the record is in one place: the entire first confirmatory execution
(2026-09-07/08) is void per `gate_collapse_evidence.json` — H3 VOID (a contrast of an
adapter against itself, reported as `+0.0000 CI [0,0] p = 1.0`), and H1/H2/H4/H5
mislabelled, as they measured task-only ReFT SFT rather than ActReg.

---

## 5. What is NOT invalidated

The audit checked these specifically. Stating them precisely is part of the record: the
scope of the retraction is bounded, and these findings rule out large parts of the
alternative-explanation space.

**The benches themselves.** `exec_bench_v3` mutation adequacy over all 66 tasks and 428
public methods: **0/428 delete-a-method mutants survive**; 2/428 gut-the-body mutants
survive (`cipher_and_latency.set_key`, `thermostat_and_energy.set_target`); **424/428**
public methods are called by their own test, and the 4 uncovered ones
(`commerce_hub.price_of`, `observatory_log.cloud_pct`, `print_shop.page_price`,
`courier_net.zone_price`) are still detected by deletion because covered methods call
them. The same probe on `exec_bench_v2` (143 methods): **0 delete-survivors**, 1
gut-survivor. **No task's test is trivially satisfiable.** `v3 ⊃ v2`: the first 30 v3
tasks are byte-identical in `source` to the 30 v2 tasks and 29/30 in `test` (the exception
is the documented pre-freeze V4 hardening of `counter_and_cart`). The 66/66 oracle floor
is legitimate — it is validity rule V3 measured on the original source, definitionally
1.00 for any task that passes the gate — and is simply not comparable to an arm's pass
rate.

**The `joint` definition.** `pass ∧ (mean_red is not None ∧ mean_red > 0)`, identically in
`factorial_eval.py:80`, `run_confirmatory.py:145` and `:713`, and `gate_sweep.py:147`, and
consumed unchanged by `analyze_confirmatory.py`, `anchor_replication.py` and the
positive-study scripts. No results file uses a divergent definition. The "no classes =
perfect cohesion" reward hack is correctly guarded in both scorers (zero classes →
`scoreable = False` → `mean_red = None` → `joint = False`); the residual hazard was
*zero-method* classes, which change 7 closes. No-ops score `joint = 0` by construction.

**Holm's implementation.** Step-down with monotone enforcement,
`adj = min(1, max(running, (m − i)·p))`, verified correct. Only the *membership* of the
pooled family was wrong (change 5), not the procedure.

**The bootstrap.** `RandomState(seed=0)`, 10 000 resamples, task as the resampling unit —
reproducible and as pre-registered (`PREREG_CONFIRMATORY.md` §3).

**Subprocess isolation.** Each generation's behaviour test runs in a fresh
`sys.executable` process against a temp file, so no state leaks between tasks or arms. The
behaviour test is always the frozen task's own test; nothing is regenerated by a model
anywhere in either harness.

**The absence of train/test leakage.** `train_corpus_bp.json` (90 synthetic pairs) has
zero whitespace-normalised source overlap with `exec_bench_v3` (66 tasks), zero with the
170-pair real corpus, and **zero shared class names** (303 training names vs 62 bench
names). `exec_bench_v3` has zero overlap with the 170-pair corpus in either direction. The
24-pair dev corpus is generated with a disjoint seed and explicitly checked against the
training corpus.

**Bit-determinism and pairing validity.** Training is bit-deterministic at fixed seed
across processes, result directories, harnesses and machine states (A4 adapters trained by
`gate_sweep` and by `run_confirmatory` differ by `‖dA‖ = ‖dB‖ = 0.0000e+00`), and
bit-identical to the older pre-instrumentation adapters — which also proves the
2026-09-08 instrumentation did not perturb the RNG or the optimisation. The same seed
yields the same data order and the same ReFT initialisation across A3/A4/A5, so
**seed-wise paired comparisons between arms are valid**.

**Also verified correct and not in question:** `A0` (`eval_adapter(None)`) is *exactly*
the identity (`B = 0` ⟹ `h + B(Ah) = h`; the fp16→fp32→fp16 round trip is lossless); loss
masking and the label shift are correct (no prompt token contributes, the first target
token is predicted, each of the `n_tgt` target tokens contributes exactly one loss term,
the loss is a mean); the sham direction is genuinely orthogonal, unit-norm, per-seed, and
does not disturb the global RNG (`cos(v,w) ≈ 5e−9`); A4 truly disables the alignment path
rather than zeroing a coefficient; the gate's *sign* matches its documentation
(`0 = before`/coupled, `1 = after`/cohesive, so `g = σ(κ(τ − s))` is large for coupled
inputs); the gate is computed on the base un-edited activation as documented; the ReFT
edit applies at all positions in both prefill and decode, at the same module in training
and generation; ℓ\* is read from each frozen probe and is not hardcoded (qwen3b/qwen7b/sc2
= 26, **granite = 16**); there is no tokenisation pathology on this corpus (max total
length 571 vs `MAX_TOK = 1024`, 0 rows skipped, 0 prompts truncated, no special token
injected mid-sequence); **batch composition and left-padding are not a confound** (30/30
byte-identical generations for qwen7b/sc2/granite and 29/30 for qwen3b across different
bench sizes under a byte-identical prompt); parse failures are counted rather than
excluded from `pass`, deliberately and as stated in the prereg, with `parses` reported
separately; and the exit-code hazard in `run_behavior_test` (a generation that calls
`sys.exit(0)` before the appended test would score PASS) has **0 hits** across all 5 808
cached confirmatory generations.

---

## 6. Re-run plan

Estimates are **measured wall-clock from the 2026-09-10 confirmatory execution** on the
single RTX 3090 in the `papercrawl` environment, used as forecasts for the re-run. They
are pre-fix timings; the post-fix run is expected to be comparable, except that the EOS
fix (change 3) should *shorten* generation where the model now terminates, and any
decision to raise the token cap (P6) would lengthen it. Phase durations below exclude
cache hits where the original run skipped work; the qwen3b train figure is imputed from
sc2_3b because qwen3b's adapters were cached in that run.

| order | step | scope | GPU estimate (RTX 3090) | hypotheses restored |
|---|---|---|---|---|
| **P0** | Run `verify_auditfix.py` and confirm all nine checks PASS | CPU only | — | none (gate on everything below) |
| **P1** | **Re-calibration** — re-fit τ per model under the corrected `youden()`; re-sweep λ ∈ {0.3, 1, 3, 10} and α ∈ {4, 8, 12, 20} per model on the disjoint 24-pair dev split; record `probe_auc` next to each τ | `phase_calib`, 4 models | ~10 min total (the 2026-09-10 run took 28 s across 4 models with dev generations cached; a cold sweep is the dominant cost) | prerequisite for all of H1–H5. **Expect failures:** `CalibrationError` will now be raised for any model whose frozen probe does not transfer to the prompt-wrapped dev distribution — which is the true state of qwen7b and sc2_3b. A model that cannot be calibrated must be reported as such, not silently run ungated (§8). |
| **P2** | **Retrain every FT adapter** under the EOS objective — A3/A4/A5 × 3 seeds × 4 models (36 adapters) | `phase_train` | **≈ 36 min** (measured: qwen7b 18.3 min, granite3b 11.2 min, sc2_3b 2.9 min; qwen3b ≈ 3 min imputed) | prerequisite for H1, H2, H3, H4, H5 |
| **P3** | **Executable surface** — 66 tasks × 6 arms × 2 prompts × 3 seeds, all four models | `phase_exec` | **≈ 4 h 30 min** (measured: qwen3b 59 min, qwen7b 76 min, sc2_3b 42 min, granite3b 91 min) | **H1, H2, H3, H4** per model, and the pooled fixed-effects family at m = 5 |
| **P4** | **Trajectory / fire-once surface** — k = 8 under the frozen multi-class-safe neutral prompt | `phase_traj` | **≈ 3 h 45 min** (measured: qwen3b 57 min, qwen7b 79 min, sc2_3b 38 min, granite3b 49 min) | **H5** |
| **P5** | **Corpus-170 surface** — all 170 real pairs, strata reported | `phase_corpus` | **≈ 11–12 h** (measured: qwen3b 2 h 44 min; the other three were interrupted, estimated at ≈ 3 h each) | secondary outcomes and the pre-registered strata reporting; no H1–H5 verdict depends on it |
| **P6** | **Token-cap sensitivity** (optional, author's decision) — re-run the exec surface at `P3_GEN_EXEC = 768` | `phase_exec`, 4 models | ≈ +4 h 30 min to +7 h | none directly; it converts the §8 `hit_cap` sensitivity arm from an *exclusion* analysis into a *measured* one, and specifically de-confounds sc2_3b H3 |
| **P7** | **Exploratory factorial re-run** — 30-task v2 bench, 4 models, under the canonical prompt and pinned decoding, with each model's own α | `replicate_model.ps1` / `factorial_eval.py` | ≈ 2–3 h (30 tasks ≈ 45 % of the 66-task surface, fewer cells) | none (exploratory); restores `tab:factorial`, the prompt × FT interaction, and the A2 arm for the three models that had a copied α. **Blocked** for any model lacking its own stage-1 α calibration — `replicate_model.ps1` now refuses rather than copying qwen3b's. |
| **P8** | **gate_sweep re-run** — fresh `results.jsonl`, `cache/` and `adapters/` in the parent directory; the archive is never read | `gate_sweep.py` | ≈ 6–8 h (200 adapters in the pre-audit sweep) | none (diagnostic); restores the gate-rate dose-response and the anchor replication |

**Confirmatory core (P0–P5): ≈ 20–21 GPU-hours.** With the exploratory re-runs (P7, P8)
and the optional cap sensitivity (P6): **≈ 32–38 GPU-hours.**

Sequencing constraints: P1 must precede P2 (λ\*, τ), P2 must precede P3–P5 (adapters),
and P3 must precede any H1–H4 verdict. P7 and P8 are independent of P3–P5 and may run on
a separate window. **No analysis output may be reported until P0 passes and the phase
feeding it has completed post-fix**; partial re-runs must not be mixed with pre-fix cells
in any table.

---

## 7. Hypotheses — unchanged

**H1–H5 are unchanged in content from `PREREG_CONFIRMATORY.md` §2.** No hypothesis has
been added, removed, reworded, re-directed, or re-scoped, and none was altered in response
to any observed result. Restated verbatim in substance:

* **H1 (package)** — ActReg + directive > base-neutral on **joint-win**.
* **H2 (write-alone)** — ActReg + neutral > base-neutral on **joint-win**.
* **H3 (anchor)** — ActReg + neutral > task-only + neutral **AND** > sham + neutral on
  **pass-rate**.
* **H4 (vs prompt)** — ActReg + directive > base + directive on **joint-win**. This
  remains the contrast the confirmatory sample size was chosen for.
* **H5 (fire-once, fixed prompt)** — with the multi-class-safe neutral prompt, fire-once
  ActReg holds ≥ 80 % of its step-1 joint-win at k = 8.

Two procedural points about the family, both of which *restore* the pre-registered
specification rather than change it:

* **Family size is m = 5.** Holm is applied within `{H1, H2, H3, H4, H5}` per model, and
  within the same five-member family for the pooled fixed-effects summary. The shipped
  analysis ran the pooled family at m = 4 (change 5); m = 5 is what `PREREG_CONFIRMATORY.md`
  §3 specifies and what the corrected code now does. This makes the pooled correction
  **more** conservative than the voided output, not less.
* **H3 is evaluated by intersection–union.** H3 is a conjunction of two one-sided
  contrasts (vs task-only A4, and vs sham A5). Its p-value is
  `p_H3 = max(p_{vs A4}, p_{vs A5})`, and for the pooled analysis each sub-contrast's
  per-task differences are pooled across models **first** and the `max` rule is applied to
  the two **pooled** sub-p-values. The reported interval is the CI of the **binding**
  (minimum-mean) sub-contrast, not a coordinate-wise minimum of the two CIs. This is the
  standard reading of the pre-registered "AND" and is now what the code implements.

Note for the reader, stated in advance rather than after the fact: the audit's 10-seed
re-analysis of the exploratory anchor found that **`A3 > A4` and `A5 > A4` are solid**
(paired means +0.633, CI [+0.520, +0.740], Wilcoxon p = 0.0020; and +0.383,
CI [+0.210, +0.560], p = 0.0078) while **`A3 > A5` — the only sub-contrast that
distinguishes the real probe direction from a random one — is not** (+0.250,
CI [+0.037, +0.453], paired-t p = 0.0552, Wilcoxon p = 0.0801). Under intersection–union,
`A3 > A5` is the binding sub-contrast, so H3's verdict will be governed by it. This is
stated here, before the re-run, so that the binding contrast cannot later be chosen to
suit the outcome.

---

## 8. Analysis decisions fixed in advance of the re-run

These conventions are fixed now, before any post-fix number exists. Where a convention
departs from `PREREG_CONFIRMATORY.md` §3 it is marked **[DEVIATION]** and must appear in
the paper's Deviations subsection.

1. **Unit of analysis: the training run (seed).** **[DEVIATION from §3, which specifies
   paired per-task contrasts.]** For any contrast between two *trained* arms (A3 vs A4,
   A3 vs A5 — i.e. both sub-contrasts of H3, and any A3-involving contrast in H1, H2, H4),
   the unit of pairing is the **training run**, paired by seed, with the per-task
   aggregate as that run's value. The pre-registered per-task paired analysis is still
   computed and reported alongside, but **the run-level analysis governs**. Reason: the
   between-seed spread dominates the effect — A3 ranges 0.433 to 0.967 across 10 seeds
   with identical initialisation and data order — so a per-task analysis at 3 seeds treats
   as fixed the quantity that carries most of the variance, and `P(a random 3-seed draw
   reverses A3 vs A5) = 0.092`. A per-task-only analysis would report a precision the
   design does not have. Contrasts that do not compare two trained arms (e.g. base vs
   base under two prompts) retain per-task pairing as their primary unit.
2. **Both tests reported; the less favourable governs.** Every contrast reports the paired
   *t*-test and the Wilcoxon signed-rank test (one-sided in the pre-registered direction,
   `zero_method="wilcox"`, i.e. zeros discarded — a sign-test-like convention for
   near-binary outcomes, stated explicitly). Where they disagree, **the less favourable
   result governs the verdict**, and both are printed. This also resolves the
   two-sided/one-sided inconsistency between the two harnesses (eval `m9`, still
   unrepaired in code — see §10.7): the confirmatory one-sided convention is the one that
   governs, and any two-sided number quoted from `factorial_eval` must be labelled as
   such.
3. **Holm within the family, m = 5**, per model and for the pooled fixed-effects summary,
   with H3 by intersection–union as in §7. α = .05 after Holm.
4. **`joint` is the primary outcome. Marginal `pass` is secondary and is reported with its
   confound named.** Every table that reports marginal `pass` must carry, in the same
   table, (a) the no-op / split rate and (b) `pass | split` (≥ 2 scoreable classes).
   Reason: on this bench `pass` is to first order a measure of how much of the input the
   model copies — cell-level `r(pass, diff_sim) = +0.594` (p = 7e−13, n = 121 cells) on
   qwen3b, +0.426 on sc2_3b, +0.550 on granite3b; task-level pass rate by `diff_sim`
   quintile runs 0.386 → 0.503 → 0.567 → 0.567 → 0.810; and `pass` is *negatively*
   correlated with the study's own primary outcome on qwen3b
   (`r(pass, joint) = −0.147`). A marginal-`pass`-only comparison is forbidden anywhere in
   the paper. Note that **H3 is pre-registered on pass-rate** and is not being re-scoped
   (§7); it will therefore be reported on pass-rate as pre-registered, *accompanied* by the
   split-conditional form and the split rate, with the confound stated in the text.
5. **Truncated generations are reported and excluded in a pre-specified sensitivity arm.**
   Every cell reports its `hit_cap` rate. The primary analysis is on all generations, as
   pre-registered. A **pre-specified sensitivity analysis** repeats every H1–H5 contrast on
   the subset with `hit_cap = False`, on the intersection of tasks for which no arm in the
   contrast was truncated, and reports the resulting `n`. If a verdict differs between the
   primary and the sensitivity analysis, **both are reported and the hypothesis is
   declared unresolved on that surface.**
6. **Constant `n` across metrics within a contrast.** `mean_red` and `diff_sim` are
   currently aggregated on a success-conditioned subset while `pass` and `joint` are not,
   so published contrasts had different `n` per metric (e.g. `pass` n = 30 vs `mean_red`
   n = 28 in the factorial). Each contrast is paired on the **intersection** of tasks
   scoreable for all reported metrics, `n` is stated once, and the scoreable rate is
   reported alongside. Where the conditioned and 0-imputed forms differ materially both
   are given. (Measured largest pre-fix distortion: qwen3b `A0|cohesion` +0.729 → +0.681,
   Δ = +0.049; every other cell ≤ 0.010.)
7. **A model that cannot be calibrated is reported, not run.** If `youden()` raises
   `CalibrationError` for a model (its frozen probe has no threshold with Youden's J > 0
   on the prompt-wrapped dev distribution), that model's gated arms are **not** trained
   and the failure is reported as a finding — namely that the frozen probe does not
   transfer to the distribution the gate is applied to. It is not silently replaced by an
   ungated run. Likewise a zero-variance gate raises `GateCollapseError` and refuses to
   train.
8. **A degenerate calibration sweep is a failed sweep.** If every λ (or α) on the dev grid
   yields joint = 0, the selection is **flagged as degenerate** and either falls back to a
   pre-registered default or is reported as uncalibrated; the continuous `mean_red`
   tie-break may not silently resolve an all-zero grid, which is how qwen3b's α\* = 12 was
   chosen. The dev selection margin (number of dev wins for the selected value vs the
   runner-up) is reported for every selected λ\* and α\*.
9. **The realised decoding policy, τ, probe AUC at τ, gate statistics, gate-validity
   Spearman, realised regulariser dose, `hit_cap` rate and `template_leak` counts are
   recorded in every results file and reported per cell.** A claim of the form
   "probe-gated" may only be made for a run whose recorded gate statistics support it.

---

## 9. Two protocol decisions taken while the author was unavailable — **flagged for explicit ratification**

Both of the following are **protocol changes, not bug fixes**. Each changes what the
training or generation process does, each is defensible on the evidence, and **each may be
overturned by the author**, in which case the re-run plan in §6 changes accordingly. They
are recorded here rather than buried in a code comment precisely so that the choice is the
author's and is visible to a reviewer.

### 9(a) — The canonical neutral prompt is the frozen v3 wording: `"# Rewrite the following Python code.\n{code}\n# Rewritten version:\n"`

**What was decided.** Where `p3_exp/common.PROMPT_NEUTRAL` (`Python class`) and
`exec_bench_v3_tasks.json["prompts"]["neutral"]` (`Python code`) disagreed, the **frozen
JSON was treated as the authority and the Python constant was changed to match it**. The
JSON was not edited. A hard assertion now prevents the two from drifting apart again.

**Why.** Two reasons, both on the record before this amendment. First, the JSON *is* the
pre-registered authority: `PREREG_CONFIRMATORY.md` §4 fixes the rewording ("class" →
"code") as a frozen pre-confirmatory fix, `exec_bench_v3_spec.md` §3 and §9 make the JSON
the single source of truth that "consumers must load tasks and prompts from", and
`bench_v3.load_prompts()` plus the frozen self-check actively refuse the word "class".
Second, the `class` wording is what induces the single-class no-op artifact that the whole
`pass` metric is confounded by: on qwen3b it raises neutral-prompt pass by +0.20 by
producing single-class echoes (`Python class` at rp = 1.05: pass 0.767, 2.17 classes;
`Python code` at rp = 1.05: pass 0.567, 2.90 classes), and exploratory finding E8 had
already shown the singular wording degrades refactored multi-class loop states.

**What it changes.** Every neutral-prompt generation in the study. The exploratory
surfaces were produced under the other wording and cannot be quoted next to a
confirmatory number until re-run (§4.1 items 1, 5; §6 P7, P8).

**The author may overturn this**, e.g. by designating the `class` wording canonical and
re-running the confirmatory surfaces instead, or by reporting both wordings as a
pre-specified factor. If overturned, the frozen JSON would have to be amended, which is
itself a further protocol deviation.

### 9(b) — EOS is appended to the training target and carries a loss term

**What was decided.** `build_examples` now appends `tok.eos_token_id` to the gold target
span and includes it in the loss (`P3_TARGET_EOS=1`, the new default). `P3_TARGET_EOS=0`
reproduces the previous objective exactly.

**Why.** All four tokenizers have `add_bos_token = add_eos_token = False`, so the target
span ended mid-stream and **no fine-tuned arm was ever taught to stop**. Generation is
greedy at a fixed token budget, so the model had to ramble past the refactored class and
every downstream measurement depended on `extract_code` salvaging a truncated, unterminated
completion. This interacts with two other findings: the 13.1 % cap-truncation rate
(change 10), and the memorisation signature in A4, where a model that has memorised the
90-pair corpus simply keeps emitting further memorised helper classes (up to 63/66
generations at seed 2 contain the generator's `_<Name>_P<i>` facade).

**What it changes.** The **training objective**. Adapters trained before this change are
not comparable to adapters trained after it, so **every** A3/A4/A5 cell on **every**
surface must be retrained and re-evaluated (§6 P2). It is the single most expensive item
in the re-run plan after the corpus surface.

**The author may overturn this.** Two coherent alternatives exist: (i) keep the no-EOS
objective and instead treat non-termination as a measured property of the arms, reporting
`hit_cap` as an outcome rather than a nuisance; or (ii) adopt EOS *and* the held-out
early-stopping split recommended by the audit (§10.5), which is a larger change than the
one taken here. The decision taken was deliberately the **minimal** one — append EOS,
change nothing else about the training budget — so that the EOS effect is not entangled
with a change to the stopping rule.

**Note on interaction.** 9(a) and 9(b) both change generation, and the re-run will apply
them together. They are therefore **not separately identified** by the re-run as planned.
If the author wants the EOS effect isolated from the prompt effect, that requires a
2 × 2 arm at additional GPU cost, which is not in the §6 plan.

---

## 10. Open defects — **not** fixed, with what a corrected experiment would require

These are real, documented, and deliberately left unrepaired because repairing them is a
redesign rather than a fix. Each is instrumented where instrumentation was cheap (§3.2), so
that a re-run makes the defect *measurable* rather than *assumed away*. **None of them is
resolved by the re-run in §6**, and any claim that depends on one of them must be withdrawn
or restated, not merely re-measured.

### 10.1 The probe-coupling dissociation is tautological (`T-C2`)

`results/probe_coupling.json` reports the before-code probe-score shift vs base as
`A3 +23.57`, `A4 +0.32`, `A5 +0.66`, and project memory records this as the mechanistic
evidence that A3 "actually moves activations toward the probe's high-cohesion side".
The probe reads `s(h) = ((h − μ)/σ)·w + b`, a linear functional with read-direction
`r = w/σ`; the rank-8 ReFT edit `h' = h + BAh` can maximise `s` exactly by writing along
`r`, and that is what the adapter learns. The contrast measures arm A3 on the scalar A3
was trained to maximise, while measuring the other arms on a direction they were never
pointed at. Measured against **its own** sham direction, A5 devotes **as much or more** of
its edit to writing along its readout (0.098–0.230 of Frobenius mass, `cos(u₁, r)`
0.32–0.48) as A3 does along the probe's (0.084–0.148, `cos` 0.27–0.39); measured against
the *real* probe direction, A5 and A4 are at chance (`cos` 0.0133 and 0.0140). The probe's
**AUC is flat across arms** (base 0.967, A3 0.957, A4 0.970, A5 0.968): only the global
offset moves, by +23.6 units on a scale whose fitted decision range on this corpus is
about [−6, +5] — a saturating offset write far outside the probe's calibrated domain, not
a representational reorganisation.

**A corrected experiment requires:** for each A5 seed, scoring the held-out before-codes
along **that seed's own sham direction** and reporting the shift (≈ 20 lines; the matched
`‖Mᵀr‖` values predict it will be of the same order as A3's +23.6); reporting the probe's
**AUC** and the effect on its **calibrated range**, not the raw offset; and, if the
prediction holds, **withdrawing the dissociation claim** entirely. Any claim of the form
"the intervention moves activations toward the monitor's high-cohesion side while the sham
does not" is unsupported as written and must not be re-published on re-run data.

### 10.2 The sham (A5) is not a dose-matched control — instrumented only (`T-C1`, root cause `T-M6`)

A3 and A5 run at the same λ, but `softplus(−score)` is a nonlinear function of a score
whose scale and offset differ completely: the real probe direction has `‖w‖ = 1.885` plus
a bias, the sham is a unit-norm random vector with no bias, and for standardised
`z ~ N(0, I)` the score standard deviations are 1.897 vs 1.006 before any training.
Measured `L_align` at step 0:

| model | A3 | A5 | ratio |
|---|---|---|---|
| qwen3b | 0.159 | 1.052 | A5 **6.62×** larger |
| qwen7b | 0.144 | 0.970 | A5 **6.75×** larger |
| sc2_3b | 2.276 | 0.812 | A3 **2.80×** larger |
| granite3b | 3.696 | 0.613 | A3 **6.03×** larger |

The imbalance is ≈ 6× and **flips sign across models**, so neither "A3 ≈ A5 ⟹ artifact"
nor "A3 > A5 ⟹ real" is supported. (The "~45×" figure from an earlier informal analysis
is **refuted**: the true qwen3b ratio is 6.62×.) The root cause is a design bug, not a
coding bug: `L_align` is evaluated on **teacher-forced gold** activations (the gold
after-code is by construction the cohesive refactoring, so the probe already scores it
positive and the constraint is nearly satisfied before training begins), while the random
direction is violated about half the time by construction.

**Status:** the realised dose (`reg_term_step0`, `reg_dose_sum`, `reg_dose_sum_first20`,
`gate_fired_frac`) is now recorded per run, so the mismatch is measurable rather than
reconstructed from printed traces. **It is not matched.**

**A corrected experiment requires:** either (a) normalising both directions to unit
score-variance on a calibration batch and giving the sham the same bias `b`, or (b)
rescaling `λ_sham` per seed so that `λ·g·L_align` at step 0 equals A3's, and reporting the
realised `Σ_t λ·g_t·L_align_t` as the dose in both arms. Additionally, addressing the root
cause requires computing `L_align` on a sampled / free-running continuation — or at
minimum on the before-code prefix positions, where the model actually needs steering —
rather than on the gold span. Until then, **the A3-vs-A5 contrast cannot be read as
"direction vs no direction"**, and since it is H3's binding sub-contrast (§7), H3's
interpretation is limited accordingly even if its verdict is significant.

### 10.3 The regulariser is a ~20-step transient — instrumented only (`T-C4`)

`L = L_task + λ·g·L_align` with `L_align` reaching **exactly 0.0** by step 20 of 200 on
qwen3b/qwen7b/granite (tail-10 % means 1e−5 to 1e−13) and `L_task` reaching ~1e−4 (final
values 3.6e−05 to 4.2e−03, median ≈ 1.3e−04). A3, A4 and A5 therefore minimise numerically
indistinguishable objectives for steps 20–200 — 90 % of training. Combined with the frozen
τ firing on only 16 of 90 pairs on qwen3b, the *entire* treatment is roughly **3–4 gated
optimizer steps**, all inside the first 20, yet end-state pass rates differ by 0.63
(A3 0.753 vs A4 0.120 over 10 seeds). A 3-step perturbation producing a 0.63 outcome
difference after 197 further shared steps is chaotic sensitivity of an unregularised
200-step Adam trajectory to its initial conditions, not a durable representational
constraint. The framing "activation-regularized fine-tuning shapes the representation" and
"durability under a monitored policy" is not supported by a term that is satisfied and
inactive for 90 % of training.

**Status:** `reg_step_below_1pct_of_step0` and `reg_steps_with_nonzero_term` are now
recorded, so the transient is visible per run.

**A corrected experiment requires:** either (a) a non-saturating objective — a margin /
hinge form `softplus(m − score)` with the margin `m` set from the probe's *calibrated*
range rather than its saturating tail — or (b) accepting the transient framing and testing
it directly with an **"A6" arm: an arbitrary early loss spike of matched magnitude with no
direction at all.** If A6 ≈ A3, the direction is irrelevant and the mechanism claim is
false. Under the present design, neither the re-run nor any amount of additional seeds can
distinguish these.

### 10.4 The gate does not correlate with coupling — instrumented only (`T-C5`)

The gate's advertised semantics ("fires only when the input looks high-coupling") are not
instantiated anywhere in the study. On qwen3b the frozen τ selects 16 of 90 training pairs
whose mean `lcom4_before` is **2.31** against the ungated 74's **2.38** — the gated subset
is, if anything, *less* coupled — with `spearman(probe score, lcom4_before) = −0.093`
(p = 0.385) and `spearman(probe score, len(code)) = −0.042` (p = 0.691). On the other
three models the same frozen τ gives `g ≡ 1.0` for all 90 pairs (§3, change 4). The cause
is the corpus: all 90 pairs come from one 5-template generator with `R ∈ {2, 3}`, so "is
this input high-coupling?" has essentially no variance to gate on, and the 0.45 sd in
probe score is noise across near-identical inputs. On qwen3b the gate is a pseudorandom
16/90 mask; elsewhere it is the constant 1.

**Status:** `gate_validity` now records `spearman(g, lcom4_before)`, gated vs ungated mean
`lcom4_before`, and the number of distinct LCOM4 values in the corpus, and logs a WARNING
when the correlation is not negative. **It does not block training.**

**A corrected experiment requires:** a training corpus with real coupling variance
(e.g. `R ∈ 1..8`, including `R = 1` non-god classes), and pre-registering
`spearman(g, lcom4_before) ≪ 0` as a **gate-validity gate** that the study must pass before
any gated result is reported. Until then, every "probe-gated policy" claim must be
restated as "a fixed per-example weight derived from a probe score that carries no
coupling signal on this corpus". Relatedly (`T-M7`, also unfixed): gates are precomputed
on the base model and never refreshed, while training moves the before-code probe score
from −5.75 to +17.8 by step ~20 — so the gate vector used for steps 20–200 describes a
model that no longer exists. A paper framing its contribution as durability "under a
**monitored** policy" cannot rest on a monitor evaluated once at t = 0; either the gate is
recomputed every N steps (cheap: 90 forward passes) with its trajectory recorded, or the
claim is restated as a fixed per-example weight.

### 10.5 Training-corpus template leakage and the A4 "ablation" — instrumented only (`T-M2`)

The 90-pair training corpus is generated from **five** method templates by one generator,
and the training budget is 200 Adam steps at lr = 1e−3 with no weight decay, no gradient
clipping, no schedule, no validation and no early stopping. `L_task` reaches 1e−05 by step
~40 — full memorisation. The memorised output template then leaks into inference: counting
the generator's signature helper-class name `class _<Name>_P<i>` in the confirmatory
generations gives **2 / 10 / 28** occurrences for A4 neutral seeds 0/1/2 and
**14 / 20 / 63** for A4 directive seeds 0/1/2 (out of 66 tasks), while A3 and A5
essentially never produce it. A4 is therefore **not a clean "no regulariser" ablation** —
it is a broken model — and the large A3−A4 and A5−A4 gaps (+0.633 and +0.383) measure "did
anything at all slow the memorisation", not "did the activation term help". That 60 % of
A3's advantage over task-only FT (+0.383 of +0.633) is reproduced by a *random orthogonal*
direction is consistent with this reading.

**Status:** `template_leak` is now counted per generation and carried into the analysis
keys, so the leakage is measurable per cell.

**A corrected experiment requires:** holding out ~15 % of the 90 pairs, early-stopping on
held-out `L_task`, reporting the step at which each arm's held-out loss bottoms, and
re-running **all** arms at the same effective-epoch budget — plus a training corpus not
generated from five templates. Note that this is the larger of the two alternatives
mentioned in §9(b); the EOS fix alone does not address it.

### 10.6 Also open (recorded for completeness; each is documented in the audits)

| id | defect | why not fixed | what a correction requires |
|---|---|---|---|
| `T-M5` | `L_align` standardises **mid-sequence** activations with a **last-token** scaler: `probe.mu/sd/w` were fitted on `hs[L][0, -1, :]` of complete raw snippets but are applied to every gold target-token position (215–388 positions per example), so `(h − μ)/σ` is not a valid standardisation there and `z·w + b` is not the probe's calibrated decision value | redesign of the objective's locus | restrict `L_align` to the final target position (matching the probe's fit), or re-fit the probe on pooled target-position activations and re-derive τ there |
| `T-M8` | λ\*/α\* selected on 2–3 dev successes out of 24, and the two harnesses ran different interventions (published anchor at λ = 3.0, confirmatory qwen3b at λ = 0.3) | the guard is specified in §8.8 but a wider dev split is a design change | widen the dev split; report the dev selection margin; refuse or fall back on an all-zero sweep |
| `T-M10` | the ReFT edit is unconstrained: `‖BA‖₂ = 2.07–3.60` across all 200 trained adapters (qwen3b mean 2.4, qwen7b 3.3, sc2 3.4), i.e. up to ~4.4× amplification of a residual-stream component, where canonical LoReFT constrains the intervention | changing the parameterisation changes the method | orthogonal parameterisation or a norm penalty, re-run. *Worth stating either way:* edit magnitude does **not** explain the arm ranking (`r(‖BA‖₂, pass)` = +0.035 qwen3b, −0.17 sc2, −0.11 granite, all n.s.), which rules out the simplest alternative explanation |
| eval `m2` | `extract_code` silently discards blocks that do not parse — a truncated trailing `class Helper` disappears while the facade instantiating it survives, and the resulting `NameError` is scored as a behaviour failure (observed: 6/66 qwen7b `A0|neutral` generations reference an undefined top-level name; 12 recorded `NameError` failures in qwen3b `A1|directive`) | interacts with the token-cap decision deferred to §6 P6 | record `n_blocks_dropped` and the dropped text; classify `n_blocks_dropped > 0` as a **format** failure reported separately from correctness |
| eval `m3` | behaviour-test `pass` is "subprocess exit code 0", so code that exits cleanly before the appended test would score PASS | **0 hits** across all 5 808 cached generations, so no number is affected | append a `print("__OK__")` sentinel after the test and require both exit 0 and the sentinel in stdout |
| eval `m5` | `lcom4_per_class` and `score_full` use `ast.walk`, so a class nested inside a method or another class counts as a top-level design unit; incidence **92 / 5 808 = 1.58 %** | kept deliberately so the fix set stays minimal; `class_counts` now reports `n_classes_nested` so it is measurable | iterate `tree.body` instead of `ast.walk` |
| eval `m9` | `factorial_eval.contrast` uses a **two-sided** Wilcoxon (the source of the paper's p = .0023 and p = .021) while `analyze_confirmatory.one_sided_greater` uses one-sided | both are defensible; mixing them in one paper is not | unify, or label every quoted p-value with its sidedness. §8.2 fixes the reporting convention; the code divergence remains |
| eval `m4`, `m6` | oracle floor runs at `timeout=30` while arm scoring runs at `timeout=20` (measured oracle runtimes: median 0.07 s, max 0.08 s — a 19.9 s margin); the dev-split equivalence check passes `args = [7, 3][:k]`, so a method with ≥ 3 parameters raises `TypeError` in both original and candidate and is declared behaviour-preserving **vacuously** | neither touches a reported surface (`m6` is used only to pick λ\* and α\* on the dev split, and is recorded in `calibration.json`) | use one timeout constant; supply an argument vector long enough for the widest signature, or drive the dev trace from the frozen task's own test |
| eval `M5` | three files historically defined `pass` differently (raw behaviour result vs `raw ∧ scoreable`); `gate_sweep`'s headline reported the ungated one | empirically null — `raw_pass == test_pass` in all 88 confirmatory cells, because unscoreable generations never pass. Both keys are now emitted with the confirmatory definitions in `factorial_eval.score_gen` | a single shared `score_generation` imported by all three harnesses; the duplicated `score_gen` bodies still exist |
| `m5` (training audit) | the `frozen` vs `frozen32` gate_sweep pair is advertised as measuring "the numerical noise floor of the pipeline at fixed seed", but the perturbation (float64 vs float32 sigmoid, ~1e−8 relative) is below float32 epsilon relative to `L_task`, so the adapters come out **bit-identical** (`‖dA‖ = ‖dB‖ = 0`) | the control is vacuous rather than wrong | any claim resting on it must be **dropped**; a real noise-floor control needs a perturbation above float32 epsilon |
| `m6` (training audit) | the gate_sweep "positive control reproduces the published anchor" assertion tolerates `\|Δ gate_mean\| < 5e−3`, which admits per-pair gate differences large enough that the `gfrz` adapters are **not** the published ones (`‖dB‖` up to 0.143 vs `‖B‖ ≈ 1.8`, ≈ 8 %); reported pass rates still land close (A3 0.822 vs 0.80, A5 0.411 vs 0.40, A4 0.0777 vs 0.0778), but given the seed sensitivity that agreement is partly luck | the anchor is being re-run anyway (§6 P8) | tighten to a per-pair max-absolute-difference check, or reuse the recorded gate vector verbatim |
| `m1`–`m3` (training audit) | three latent index/truncation hazards: `gates[idx]` indexes `examples` while `precompute_gates` iterates all `rows` (one skipped row would shift every subsequent gate onto the wrong example); the training prompt is truncated **from the right**, which would delete the `# Refactored version:\n` instruction suffix for long inputs; and the gate prompt is truncated at `MAX_TOK` while the training prompt is truncated at `MAX_TOK − len(tgt)` | **0 occurrences on this corpus** (0 rows skipped, 0 prompts truncated, max total length 571 vs `MAX_TOK = 1024`, 0 gate/train prompt mismatches across all 90 pairs and all four tokenizers) | return `(examples, kept_indices)` and index gates by row id; truncate the *code*, keeping the instruction suffix; use one truncation budget. **These become live the moment the corpus changes** — in particular under the wider-`R` corpus that §10.4 requires |

---

## 11. Record-keeping

| artifact | location |
|---|---|
| Training-pipeline audit (5 critical, 10 major, 15 verified-correct, 10 minor) | `confirmatory/diagnostics/code_audit/CODE_AUDIT_TRAINING.md` |
| Evaluation-pipeline audit (3 critical, 7 major, 9 minor, 12 verified-correct) | `confirmatory/diagnostics/code_audit/CODE_AUDIT_EVAL.md` |
| Training-side diagnostics `d1`–`d7` (reproduce every training number quoted above) | `confirmatory/diagnostics/code_audit/` |
| Evaluation-side diagnostics `d1`–`d18` (incl. the two GPU isolation runs `d12`, `d13`) | `confirmatory/diagnostics/code_audit/eval/` |
| Fix verification harness (9 checks, CPU-only, non-zero exit on failure) | `confirmatory/diagnostics/code_audit/verify_auditfix.py` |
| Scoring-only re-computation, 88 cells, generation text unchanged | `confirmatory/diagnostics/code_audit/recompute_auditfix.{py,json}` |
| Pre-fix source of every changed file | `<file>.preauditfix-bak`, alongside each file |
| First voided execution (gate collapse, 2026-09-08) | `confirmatory/diagnostics/gate_collapse_evidence.json`; data at `confirmatory/quarantine/gate_collapse_20260908_224109/` |
| Superseded gate-sweep surface | `confirmatory/diagnostics/gate_sweep/archive_prefix_20260920/README.md` |
| Uncalibrated-A2 markers | `results_q7b/README_INVALID_A2.md`, `results_sc2/README_INVALID_A2.md`, `results_granite/README_INVALID_A2.md` |

**Ratification.** This amendment takes effect for the re-run described in §6 upon the
author's ratification of §9(a) and §9(b). If either is overturned, §3 (changes 2, 3), §4
and §6 must be revised before any re-run is launched. The paper's Deviations subsection
must cite this document and reproduce, at minimum, §3.1, §4.1, §8's `[DEVIATION]` items,
§9 and §10.
