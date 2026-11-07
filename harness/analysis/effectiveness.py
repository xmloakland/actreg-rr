"""Effectiveness of the selected settings on the test tasks (RQ3, confirmatory replication).

Preserving the neutral-prompt pass rate shows that a setting is safe; this script asks
whether the model also refactors better under the directive prompt. For every model and
every condition the replication evaluated at its selected setting (round 1 in
runs_confirm, round 2 on Qwen-7B in runs_confirm2), over the test seeds on the 36 test
tasks T, it computes

  (a) the directive joint-win (test pass AND mean-LCOM4 reduction > 0) mean over runs, its
      paired difference against the directive prompt alone (the base model's cfA cell,
      restricted to T) with a 95% t interval over runs, as confirm.py does, and the same
      difference paired over the 36 tasks (each task's joint-win averaged over runs);
  (b) the LCOM4 reduction on passing directive outputs, pooled over runs x tasks: median,
      IQR, share with mean_red > 0 and share with mean_red >= 1;
  (c) "unchanged" shares: the share of neutral outputs identical to the base model's
      neutral output (gen.strip() equality, the convention of fill_confirm.mechanism), the
      same share with all whitespace removed, the same two shares under the directive
      prompt, and the mean diff_sim (similarity of output to input) under each prompt;
  (d) the directive joint-win by task difficulty (easy / medium / hard);
  (e) the directive pass rate.

Every number is computed from the stored cell files; nothing is typed in. The script
reimplements confirm._paired (ten lines) instead of importing actreg2.confirm, whose
import pulls in torch through actreg2.run. The reimplementation is checked against the
stored CONFIRM_RESULTS.json contrasts at run time (see crosscheck()).

Usage, from the repository root:
    python harness/analysis/effectiveness.py [--json PATH] [--md PATH] [--gen DIR]
                                             [--confirm DIR] [--confirm2 DIR]
Writes effectiveness.json and effectiveness.md next to this file and the LaTeX table
bodies effectiveness_main.tex and effectiveness_difficulty.tex into sections/gen/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
CONFIRM = os.path.join(ROOT, "runs_confirm")
CONFIRM2 = os.path.join(ROOT, "runs_confirm2")
GEN = os.path.join(ROOT, "paper", "manuscript", "sections", "gen")
OUT_JSON = os.path.join(HERE, "effectiveness.json")
OUT_MD = os.path.join(HERE, "effectiveness.md")
MODELS = [("qwen3b", "Qwen-3B"), ("sc2_3b", "StarCoder2-3B"),
          ("granite3b", "Granite-3B"), ("qwen7b", "Qwen-7B")]
LABELS = {"base": "Base model / prompt alone", "edit_plain": "Small edit, plain",
          "edit_actreg": r"Small edit, regularized", "edit_sham": "Small edit, sham",
          "lora_plain": "LoRA, plain", "lora_actreg": r"LoRA, regularized",
          "edit_transferred": r"Small edit, regularized, transferred",
          "supp.edit_transferred_sham": "Small edit, sham, transferred setting",
          "supp.edit3_actreg": r"Three edits, regularized", "supp.edit3_sham": "Three edits, sham"}
ORDER = list(LABELS)
DIFFS = ("easy", "medium", "hard")
NAN = float("nan")


# ------------------------------------------------------------------ small helpers
def same_as_base(gen: str, base_gen: str) -> bool:
    """The paper's 'same as base' test (fill_confirm.mechanism): equal after strip()."""
    return gen.strip() == base_gen.strip()


def same_ignoring_ws(gen: str, base_gen: str) -> bool:
    """Equal after removing every whitespace character."""
    return "".join(gen.split()) == "".join(base_gen.split())


def t_interval(d: list[float] | np.ndarray) -> dict:
    """Mean of paired differences with a 95% t interval, as confirm._paired reports it."""
    d = np.asarray(d, float)
    n = int(d.size)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else NAN, "sd": NAN, "lo": NAN,
                "hi": NAN, "p": NAN, "n_positive": int((d > 0).sum())}
    m, sd = float(d.mean()), float(d.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    p = 1.0 if sd == 0 and m == 0 else (0.0 if sd == 0 else float(stats.ttest_1samp(d, 0.0).pvalue))
    return {"n": n, "mean": m, "sd": sd, "lo": m - h, "hi": m + h, "p": p,
            "n_positive": int((d > 0).sum())}


def mean_sd(xs: list[float]) -> dict:
    a = np.asarray(xs, float)
    return {"n": int(a.size), "mean": float(a.mean()) if a.size else NAN,
            "sd": float(a.std(ddof=1)) if a.size > 1 else NAN}


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_arm(arm: str) -> tuple[str, int]:
    """An arm key 'nx__<model>__...__s<seed>' as (setting stem, seed)."""
    stem, seed = arm.rsplit("__s", 1)
    return stem, int(seed)


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace("\\", "/")


# ------------------------------------------------------------------ loading cells
def base_cells(root: str, model: str, n_val: int) -> dict:
    """Base-model cfA cells restricted to T (the recs after the first n_val)."""
    out = {}
    for prompt in ("neutral", "directive"):
        p = os.path.join(root, model, "cells", "cfA__base-%s__%s.json" % (model, prompt))
        d = load(p)
        if len(d["recs"]) != d["summary"]["n"]:
            raise ValueError("record count disagrees with summary in " + p)
        out[prompt] = {"path": p, "recs": d["recs"][n_val:], "all": d["recs"]}
    return out


def find_cells(root: str, model: str, prefix: str) -> dict:
    """cfT cells grouped as {condition: {prompt: {seed: path}}} by meta.job.cell."""
    cells_dir = os.path.join(root, model, "cells")
    out: dict = {}
    for name in sorted(os.listdir(cells_dir)):
        if not name.startswith("cfT__"):
            continue
        p = os.path.join(cells_dir, name)
        job = load(p)["meta"]["job"]
        if not job["cell"].startswith(prefix):
            continue
        cond = job["cell"][len(prefix):]
        out.setdefault(cond, {}).setdefault(job["prompt"], {})[split_arm(job["arm"])[1]] = p
    return out


def check_run(d: dict, base_ids: list[str], path: str) -> None:
    """A cfT cell must cover exactly the T tasks in the base order."""
    ids = [r["id"] for r in d["recs"]]
    if ids != base_ids:
        raise ValueError("task ids differ from the base T set in " + path)
    if d["summary"]["n"] != len(ids):
        raise ValueError("summary.n disagrees with record count in " + path)
    joint = float(np.mean([r["joint"] for r in d["recs"]]))
    if abs(joint - d["summary"]["joint"]) > 1e-9:
        raise ValueError("summary.joint does not equal the mean of recs in " + path)


# ------------------------------------------------------------------ per-run metrics
def diff_sims(recs: list[dict]) -> dict:
    vals = [r["diff_sim"] for r in recs if r.get("diff_sim") is not None]
    return {"mean": float(np.mean(vals)) if vals else NAN, "n": len(vals),
            "n_missing": len(recs) - len(vals)}


def run_metrics(dir_recs: list[dict], neu_recs: list[dict], base: dict) -> dict:
    """Everything one training run contributes, computed from its two cells."""
    bd, bn = base["directive"]["recs"], base["neutral"]["recs"]
    joint = [float(r["joint"]) for r in dir_recs]
    passing = [r["mean_red"] for r in dir_recs if r["test_pass"]]
    by_diff = {k: float(np.mean([j for j, r in zip(joint, dir_recs) if r["difficulty"] == k]))
               for k in DIFFS}
    return {
        "joint": float(np.mean(joint)), "pass": float(np.mean([r["test_pass"] for r in dir_recs])),
        "task_joint": joint, "joint_by_difficulty": by_diff,
        "passing_mean_red": [float(x) for x in passing if x is not None],
        "n_passing_unscored": sum(x is None for x in passing),
        "same_neutral": float(np.mean([same_as_base(r["gen"], b["gen"]) for r, b in zip(neu_recs, bn)])),
        "same_neutral_nows": float(np.mean([same_ignoring_ws(r["gen"], b["gen"]) for r, b in zip(neu_recs, bn)])),
        "same_directive": float(np.mean([same_as_base(r["gen"], b["gen"]) for r, b in zip(dir_recs, bd)])),
        "same_directive_nows": float(np.mean([same_ignoring_ws(r["gen"], b["gen"]) for r, b in zip(dir_recs, bd)])),
        "diff_sim_neutral": diff_sims(neu_recs), "diff_sim_directive": diff_sims(dir_recs)}


def reduction_stats(pooled: list[float]) -> dict:
    """(b): LCOM4 reduction on passing directive outputs, pooled over runs x tasks."""
    if not pooled:
        return {"n_passing": 0, "median": NAN, "q25": NAN, "q75": NAN, "mean": NAN,
                "share_gt0": NAN, "share_ge1": NAN}
    a = np.asarray(pooled, float)
    q25, med, q75 = (float(x) for x in np.percentile(a, [25, 50, 75]))
    return {"n_passing": int(a.size), "median": med, "q25": q25, "q75": q75,
            "mean": float(a.mean()), "share_gt0": float((a > 0).mean()),
            "share_ge1": float((a >= 1).mean())}


def aggregate(runs: dict, base_dir: list[dict]) -> dict:
    """Combine per-seed metrics into (a)-(e); base_dir are the base directive T records."""
    seeds = sorted(runs)
    base_task = np.array([float(r["joint"]) for r in base_dir])
    base_joint = float(base_task.mean())
    rj = [runs[s]["joint"] for s in seeds]
    task_mean = np.mean([runs[s]["task_joint"] for s in seeds], axis=0)
    per_task = t_interval(task_mean - base_task)
    per_task["mean_over_tasks_equals_run_mean"] = bool(
        abs(per_task["mean"] - (float(np.mean(rj)) - base_joint)) < 1e-9)
    pooled = [x for s in seeds for x in runs[s]["passing_mean_red"]]
    by_diff = {k: mean_sd([runs[s]["joint_by_difficulty"][k] for s in seeds]) for k in DIFFS}
    for k in DIFFS:
        by_diff[k]["base"] = float(np.mean([r["joint"] for r in base_dir if r["difficulty"] == k]))
        by_diff[k]["n_tasks"] = sum(r["difficulty"] == k for r in base_dir)
    return {
        "n_runs": len(seeds), "seeds": seeds,
        "directive_joint": mean_sd(rj),
        "delta_vs_prompt_runs": t_interval(np.asarray(rj) - base_joint),
        "delta_vs_prompt_tasks": per_task,
        "reduction_on_passing": reduction_stats(pooled),
        "n_passing_unscored": sum(runs[s]["n_passing_unscored"] for s in seeds),
        "same_as_base": {k: mean_sd([runs[s][k] for s in seeds]) for k in
                         ("same_neutral", "same_neutral_nows", "same_directive", "same_directive_nows")},
        "diff_sim": {p: {"mean": float(np.mean([runs[s]["diff_sim_" + p]["mean"] for s in seeds])),
                         "n_missing": sum(runs[s]["diff_sim_" + p]["n_missing"] for s in seeds)}
                     for p in ("neutral", "directive")},
        "joint_by_difficulty": by_diff,
        "directive_pass": mean_sd([runs[s]["pass"] for s in seeds])}


def base_summary(base: dict) -> dict:
    """The base model's own row: one cell per prompt, no runs to average over."""
    bd, bn = base["directive"]["recs"], base["neutral"]["recs"]
    red = reduction_stats([float(r["mean_red"]) for r in bd if r["test_pass"] and r["mean_red"] is not None])
    return {
        "n_runs": 1, "seeds": [],
        "directive_joint": {"n": 1, "mean": float(np.mean([r["joint"] for r in bd])), "sd": NAN},
        "delta_vs_prompt_runs": None, "delta_vs_prompt_tasks": None,
        "reduction_on_passing": red,
        "n_passing_unscored": sum(r["test_pass"] and r["mean_red"] is None for r in bd),
        "same_as_base": None,
        "diff_sim": {"neutral": diff_sims(bn), "directive": diff_sims(bd)},
        "joint_by_difficulty": {k: {"mean": float(np.mean([r["joint"] for r in bd if r["difficulty"] == k])),
                                    "sd": NAN, "n_tasks": sum(r["difficulty"] == k for r in bd)}
                                for k in DIFFS},
        "directive_pass": {"n": 1, "mean": float(np.mean([r["test_pass"] for r in bd])), "sd": NAN},
        "cells": {"neutral": rel(base["neutral"]["path"]), "directive": rel(base["directive"]["path"])}}


# ------------------------------------------------------------------ one tree
def analyse_tree(root: str, model: str, prefix: str, seeds: list[int], n_val: int,
                 round_no: int) -> dict:
    base = base_cells(root, model, n_val)
    base_ids = [r["id"] for r in base["directive"]["recs"]]
    if base_ids != [r["id"] for r in base["neutral"]["recs"]]:
        raise ValueError("base neutral and directive cells list different tasks")
    out = {"round": round_no, "tree": rel(root), "n_val": n_val, "n_test": len(base_ids),
           "test_seeds": seeds, "conditions": {"base": base_summary(base)}}
    for cond, prompts in find_cells(root, model, prefix).items():
        got = sorted(prompts.get("directive", {}))
        if got != seeds or sorted(prompts.get("neutral", {})) != seeds:
            raise ValueError("%s/%s: seeds %s do not match the design %s" % (model, cond, got, seeds))
        runs, cells, stem = {}, {"directive": [], "neutral": []}, None
        for s in seeds:
            d = load(prompts["directive"][s])
            n = load(prompts["neutral"][s])
            check_run(d, base_ids, prompts["directive"][s])
            check_run(n, base_ids, prompts["neutral"][s])
            stem = split_arm(d["meta"]["job"]["arm"])[0]
            runs[s] = run_metrics(d["recs"], n["recs"], base)
            cells["directive"].append(rel(prompts["directive"][s]))
            cells["neutral"].append(rel(prompts["neutral"][s]))
        rec = aggregate(runs, base["directive"]["recs"])
        rec.update({"arm": stem, "cells": cells, "per_run_joint": {str(s): runs[s]["joint"] for s in seeds}})
        out["conditions"][cond] = rec
    return out


# ------------------------------------------------------------------ cross-checks
def tex_joint(path: str, model_name: str | None, label: str) -> float | None:
    """The 'directive joint-win' printed for one row of a generated test table."""
    if not os.path.exists(path):
        return None
    block_on, col = model_name is None, (0 if model_name is None else 1)
    with open(path, encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.rstrip("\\\n ").split("&")]
            if model_name is not None and cells[0]:
                block_on = cells[0] == model_name
            if block_on and len(cells) > 2 and cells[col] == label:
                return float(cells[-1].split()[0])
    return None


def crosscheck(res: dict, gen: str, confirm: str, confirm2: str) -> dict:
    """Our ActReg joint-win against confirm_test.tex / confirm2_test.tex and the reports."""
    out = {}
    r1 = load(os.path.join(confirm, "CONFIRM_RESULTS.json"))["models"]
    r2 = load(os.path.join(confirm2, "CONFIRM2_RESULTS.json"))
    for m, name in MODELS:
        for rnd, key in ((1, m), (2, m + "@2")):
            if key not in res["models"] or "edit_actreg" not in res["models"][key]["conditions"]:
                continue
            c = res["models"][key]["conditions"]["edit_actreg"]
            ours = c["directive_joint"]["mean"]
            tex = tex_joint(os.path.join(gen, "confirm_test.tex" if rnd == 1 else "confirm2_test.tex"),
                            name if rnd == 1 else None, LABELS["edit_actreg"])
            rep = (r1[m]["test"]["edit_actreg"]["T_directive_joint"] if rnd == 1
                   else r2["test"]["edit_actreg"]["T_directive_joint"])
            con = (r1[m]["contrasts"] if rnd == 1 else r2["contrasts"])["edit_actreg_vs_base"][
                "T_directive_joint_vs_prompt_only"]
            d = c["delta_vs_prompt_runs"]
            out[key] = {"ours": ours, "ours_2dp": "%.2f" % ours, "tex": tex,
                        "tex_match": tex is not None and "%.2f" % ours == "%.2f" % tex,
                        "report_T_directive_joint": rep, "report_match": abs(ours - rep) < 1e-9,
                        "delta_ours": [d["mean"], d["lo"], d["hi"]],
                        "delta_report": [con["mean"], con["lo"], con["hi"]],
                        "delta_match": all(abs(d[k] - con[k]) < 1e-9 for k in ("mean", "lo", "hi"))}
            if rnd == 1:
                out[key]["same_neutral_vs_mechanism_tex"] = same_check(res, gen, m, name)
    return out


def same_check(res: dict, gen: str, model: str, name: str) -> dict:
    """Our 'same as base' neutral share against the percentage in confirm_mechanism.tex."""
    out, path = {}, os.path.join(gen, "confirm_mechanism.tex")
    for cond in ("edit_plain", "edit_actreg", "edit_sham"):
        c = res["models"][model]["conditions"].get(cond)
        tex = tex_cell(path, name, LABELS[cond], 2)
        if c is None or tex is None:
            continue
        ours = c["same_as_base"]["same_neutral"]["mean"]
        out[cond] = {"ours": ours, "ours_pct": round(100 * ours), "tex_pct": int(tex.rstrip("\\%")),
                     "match": round(100 * ours) == int(tex.rstrip("\\%"))}
    return out


def tex_cell(path: str, model_name: str, label: str, col: int) -> str | None:
    """Cell `col` (counted after the label column) of one row of a generated table."""
    if not os.path.exists(path):
        return None
    block_on = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            cells = [c.strip() for c in line.rstrip("\\\n ").split("&")]
            if cells[0]:
                block_on = cells[0] == model_name
            if block_on and len(cells) > col + 2 and cells[1] == label:
                return cells[col + 2]
    return None


# ------------------------------------------------------------------ LaTeX bodies
def f2(x: float) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.2f" % x


def pct(x: float) -> str:
    return "--" if x is None or math.isnan(x) else "%d\\%%" % round(100 * x)


def row_main(c: dict) -> list[str]:
    d, red, sim = c["delta_vs_prompt_runs"], c["reduction_on_passing"], c["diff_sim"]
    same = c["same_as_base"]
    return [f2(c["directive_joint"]["mean"]) + ("" if same is None else " (%s)" % f2(c["directive_joint"]["sd"])),
            "--" if d is None else "$%+.2f$ [$%+.2f$, $%+.2f$]" % (d["mean"], d["lo"], d["hi"]),
            "%s [%s, %s]" % (f2(red["median"]), f2(red["q25"]), f2(red["q75"])),
            pct(red["share_gt0"]), "--" if same is None else pct(same["same_neutral"]["mean"]),
            "%s / %s" % (f2(sim["neutral"]["mean"]), f2(sim["directive"]["mean"]))]


def row_diff(c: dict) -> list[str]:
    bd = c["joint_by_difficulty"]
    return [f2(bd[k]["mean"]) + ("" if c["same_as_base"] is None else " (%s)" % f2(bd[k]["sd"]))
            for k in DIFFS]


def table(res: dict, row_fn) -> str:
    L, blocks = [], [(m, name, m) for m, name in MODELS] + [("qwen7b", "Qwen-7B, round 2", "qwen7b@2")]
    blocks = [b for b in blocks if b[2] in res["models"]]
    for i, (m, name, key) in enumerate(blocks):
        conds = res["models"][key]["conditions"]
        for j, cond in enumerate(k for k in ORDER if k in conds):
            L.append("%s & %s & %s \\\\" % (name if j == 0 else "", LABELS[cond],
                                            " & ".join(row_fn(conds[cond]))))
        L.append(r"\midrule" if i < len(blocks) - 1 else r"\bottomrule")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ markdown
def md_report(res: dict, cmd: str) -> str:
    L = ["# Effectiveness of the selected settings on T (RQ3)", "",
         "Generated %s by `%s`." % (res["meta"]["generated_at"], cmd),
         "Script: `%s`. Inputs: %s." % (rel(os.path.abspath(__file__)),
                                        ", ".join("`%s`" % x for x in res["meta"]["inputs"])),
         "Source cells of every number are listed per condition in `effectiveness.json` "
         "(`cells`). Conventions: joint-win = test pass AND mean-LCOM4 reduction > 0 (the "
         "`joint` field); T = records after the first %d of each cfA base cell and all records "
         "of a cfT cell; intervals are 95%% t intervals, over runs (one value per seed) or over "
         "the 36 tasks (each task averaged over runs); 'same as base' = output equal to the base "
         "model's output for the same task and prompt after `str.strip()` (the convention of "
         "`fill_confirm.mechanism`), and 'no-ws' with all whitespace removed; the LCOM4 "
         "reduction is pooled over runs x tasks among directive outputs that pass. `diff_sim` is "
         "null for an output that does not parse; such records are left out of the mean and "
         "counted in `n_missing`. NaN appears only where a value has no definition: the SD and "
         "intervals of the base row, which is one cell, not a set of runs." % res["meta"]["n_val"], ""]
    L += ["## Cross-check: ActReg small edit, directive joint-win", "",
          "| model | ours | 2 dp | confirm_test.tex | tex match | report | report match | delta ours | delta report | delta match |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in res["crosscheck"].items():
        L.append("| %s | %.6f | %s | %s | %s | %.6f | %s | %s | %s | %s |" % (
            k, c["ours"], c["ours_2dp"], c["tex"], c["tex_match"], c["report_T_directive_joint"],
            c["report_match"], ["%.4f" % v for v in c["delta_ours"]],
            ["%.4f" % v for v in c["delta_report"]], c["delta_match"]))
    L += ["", "Neutral 'same as base' share against confirm_mechanism.tex (percent): " + "; ".join(
        "%s/%s ours %d tex %d %s" % (k, cond, v["ours_pct"], v["tex_pct"], "ok" if v["match"] else "MISMATCH")
        for k, c in res["crosscheck"].items()
        for cond, v in c.get("same_neutral_vs_mechanism_tex", {}).items())]
    for key, mres in res["models"].items():
        L += ["", "## %s (round %d, tree `%s`, %d test tasks, seeds %s)" % (
            key, mres["round"], mres["tree"], mres["n_test"],
            "%d-%d" % (mres["test_seeds"][0], mres["test_seeds"][-1]) if mres["test_seeds"] else "-"), "",
              "| condition | arm | runs | joint-win (sd) | delta vs prompt, runs [95% CI] | delta, tasks [95% CI] | "
              "pass | n passing | median red [IQR] | share>0 | share>=1 | same neutral | same neutral no-ws | "
              "same directive | diff_sim neu / dir | easy | medium | hard |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cond in (k for k in ORDER if k in mres["conditions"]):
            c = mres["conditions"][cond]
            L.append(md_row(cond, c))
    return "\n".join(L) + "\n"


def md_row(cond: str, c: dict) -> str:
    d, dt_, red, s = c["delta_vs_prompt_runs"], c["delta_vs_prompt_tasks"], c["reduction_on_passing"], c["same_as_base"]
    ci = lambda x: "--" if x is None else "%+.3f [%+.3f, %+.3f]" % (x["mean"], x["lo"], x["hi"])
    f3 = lambda x: "--" if x is None or math.isnan(x) else "%.3f" % x
    bd = c["joint_by_difficulty"]
    return "| %s | %s | %d | %s (%s) | %s | %s | %s | %d | %s [%s, %s] | %s | %s | %s | %s | %s | %s / %s | %s | %s | %s |" % (
        cond, c.get("arm", "cfA base"), c["n_runs"], f3(c["directive_joint"]["mean"]),
        f3(c["directive_joint"]["sd"]), ci(d), ci(dt_), f3(c["directive_pass"]["mean"]),
        red["n_passing"], f3(red["median"]), f3(red["q25"]), f3(red["q75"]), f3(red["share_gt0"]),
        f3(red["share_ge1"]), "--" if s is None else f3(s["same_neutral"]["mean"]),
        "--" if s is None else f3(s["same_neutral_nows"]["mean"]),
        "--" if s is None else f3(s["same_directive"]["mean"]),
        f3(c["diff_sim"]["neutral"]["mean"]), f3(c["diff_sim"]["directive"]["mean"]),
        f3(bd["easy"]["mean"]), f3(bd["medium"]["mean"]), f3(bd["hard"]["mean"]))


# ------------------------------------------------------------------ main
def build(confirm: str, confirm2: str, gen: str) -> dict:
    r1 = load(os.path.join(confirm, "CONFIRM_RESULTS.json"))
    d2 = load(os.path.join(confirm2, "DESIGN2.json"))
    n_val = r1["design"]["n_val"]
    if d2["n_val"] != n_val:
        raise ValueError("the two rounds disagree on n_val")
    res = {"meta": {"generated_at": dt.datetime.now().isoformat(timespec="seconds"),
                    "n_val": n_val, "seeds_round1": r1["design"]["seeds_test"],
                    "seeds_round2": d2["seeds_test"],
                    "inputs": [rel(confirm) + "/<model>/cells/cfA__base-*.json and cfT__*.json",
                               rel(confirm) + "/CONFIRM_RESULTS.json (design.seeds_test, design.n_val, contrasts)",
                               rel(confirm2) + "/qwen7b/cells/cfA__base-*.json and cfT__*.json",
                               rel(confirm2) + "/DESIGN2.json (seeds_test, n_val)",
                               rel(confirm2) + "/CONFIRM2_RESULTS.json (contrasts)",
                               rel(gen) + "/confirm_test.tex and confirm2_test.tex (cross-check only)"]},
           "models": {}}
    for m, _ in MODELS:
        if m in r1["models"]:
            res["models"][m] = analyse_tree(confirm, m, "test.", r1["design"]["seeds_test"], n_val, 1)
            # the supplement cells live in the same tree under a different prefix
            supp = analyse_tree(confirm, m, "supp.", r1["design"]["seeds_test"], n_val, 1)["conditions"]
            res["models"][m]["conditions"].update({"supp." + k: v for k, v in supp.items() if k != "base"})
    if os.path.isdir(os.path.join(confirm2, d2["model"], "cells")):
        res["models"][d2["model"] + "@2"] = analyse_tree(confirm2, d2["model"], "test2.", d2["seeds_test"], n_val, 2)
    res["crosscheck"] = crosscheck(res, gen, confirm, confirm2)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", default=OUT_JSON)
    ap.add_argument("--md", default=OUT_MD)
    ap.add_argument("--gen", default=GEN)
    ap.add_argument("--confirm", default=CONFIRM)
    ap.add_argument("--confirm2", default=CONFIRM2)
    a = ap.parse_args(argv)
    res = build(a.confirm, a.confirm2, a.gen)
    cmd = "python harness/analysis/effectiveness.py" + (" " + " ".join(argv) if argv else "")
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(a.md, "w", encoding="utf-8") as f:
        f.write(md_report(res, cmd))
    os.makedirs(a.gen, exist_ok=True)
    for name, fn in (("effectiveness_main", row_main), ("effectiveness_difficulty", row_diff)):
        with open(os.path.join(a.gen, name + ".tex"), "w", encoding="utf-8") as f:
            f.write(table(res, fn))
    ok = True
    for k, c in res["crosscheck"].items():
        same = c.get("same_neutral_vs_mechanism_tex", {})
        print("crosscheck %-10s ours=%.6f (%s) tex=%s tex_match=%s report_match=%s delta_match=%s "
              "same_vs_mechanism=%s" % (k, c["ours"], c["ours_2dp"], c["tex"], c["tex_match"],
                                        c["report_match"], c["delta_match"],
                                        {kk: v["match"] for kk, v in same.items()} or "n/a"))
        ok &= c["tex_match"] and c["report_match"] and c["delta_match"] and all(v["match"] for v in same.values())
    print("wrote", a.json, a.md, "and 2 table bodies in", a.gen)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
