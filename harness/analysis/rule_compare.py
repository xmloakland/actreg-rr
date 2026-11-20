"""Head-to-head comparison of selection rules on the stored exploratory grid (CPU, read-only).

Re-analysis: every rule sees the same candidate set per (model, approach) group, only its
validation (V, first 30 tasks) quantities, and is scored on the held-out test tasks (T, last
36). The candidate sets are what happened to be stored (2 to 7 settings per group, 5 to 77
runs behind a setting); the proposed rule was written after these runs were seen, so it is
in-sample here, and its prospective application in the confirmatory tree is its only
out-of-sample evidence. Design, rule definitions and data layer: rule_compare_rules.py and
rule_compare_data.py.

Usage, from D:/actreg_rr:
    C:/Users/yangx/miniconda3/envs/actreg2/python.exe -X utf8 harness/analysis/rule_compare.py
Writes harness/analysis/rule_compare.{json,md}, rule_compare_curve_<model>.csv and the LaTeX
bodies paper/manuscript/sections/gen/rule_compare_<model>.tex, rule_compare_summary.tex,
rule_compare_lowlr.tex (lowest safe lr, rule_compare_lowlr.py), rule_compare_hardv.tex (split
sensitivity, rule_compare_splits.py), rule_compare_ties.tex (rule_compare_ties.py) and
rule_compare_oos.tex and rule_compare_oos_same.tex (every rule's pick scored out of sample, mixed and same source,
rule_compare_oos_table.py).
Running it twice gives byte-identical JSON (sorted keys, fixed seeds, no timestamps).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rule_compare_data as D  # noqa: E402
import rule_compare_lowlr as LW  # noqa: E402
import rule_compare_oos as O  # noqa: E402
import rule_compare_oos_table as OT  # noqa: E402
import rule_compare_rules as R  # noqa: E402
import rule_compare_splits as SP  # noqa: E402
import rule_compare_ties as TI  # noqa: E402
import select_config as sc  # noqa: E402

GEN = os.path.join(D.ROOT, "paper", "manuscript", "sections", "gen")
REF_JSON = os.path.join(HERE, "select_config.json")
CMD = "python -X utf8 harness/analysis/rule_compare.py"
NAMES = {"qwen3b": "Qwen-3B", "sc2_3b": "StarCoder2-3B", "granite3b": "Granite-3B", "qwen7b": "Qwen-7B"}
RULE_TEX = {"R-inherited": "Inherited (reference)", "R-proposed": "Proposed", "R-rewrite": "Proposed + rewrite",
            "R-safety": "Safety only", "R-usefulness": "Usefulness only",
            "R-lowlr": "Lowest lr, unconstrained", "R-lowlr-safe": "Lowest safe lr",
            "R-loss": "Lowest training loss", "R-none": "No selection (mean)", "oracle_pass": "Oracle, pass ($T$)",
            "oracle_joint": "Oracle, joint-win ($T$)"}
APPR_TEX = {"edit plain": "Small edit, plain", "edit + ActReg": r"Small edit, regularized",
            "LoRA plain": "LoRA, plain", "LoRA + ActReg": r"LoRA, regularized",
            "3 edits plain": "Three edits, plain", "3 edits + ActReg": r"Three edits, regularized"}
AGG = ("T_neutral", "T_directive", "unchanged", "regret_pass", "regret_joint")


def design() -> dict:
    return {"unit": "(model, approach) group of select_config.GROUPS; groups with one candidate are "
                    "listed and excluded from every aggregate; '(escalated)' groups are reported "
                    "separately and excluded from aggregates",
            "V": "V: first %d benchmark tasks; T: the remaining 36" % sc.N_VAL,
            "delta_safety": D.DELTA, "collapse_threshold_T_pass": D.COLLAPSE, "collapse_definition": D.COLLAPSE_DEF,
            "rewrite_identity_max": R.REWRITE_MAX, "min_runs_per_candidate": D.MIN_RUNS,
            "run_inclusion": "a run enters a candidate only with both prompt cells stored",
            "bootstrap": {"k_runs_per_candidate": R.K_BUDGET, "B": R.B_BOOT, "seed": R.SEED,
                          "scoring": "rules see the draw's V means; the pick is scored on the full cell's T"},
            "budget_curve": {"B": R.B_CURVE, "seed": R.SEED,
                             "draws": "k of K candidates without replacement, rules on full-data V means"},
            "trees": {"main": D.MAIN_TREE, "next": D.NEXT_TREE, "confirm": O.CONFIRM_TREE, "s1b": O.S1B_TREE},
            "oos_bootstrap": {"B": OT.B_OOS, "seed": OT.SEED, "unit": "groups of the confirmatory selection stage"},
            "loss_rule_note": "R-loss is the only loss-like rule: %s. A validation loss cannot be computed "
                              "on V because the benchmark tasks carry no reference refactoring (no target to "
                              "score a loss against); the only other loss-like rule is the development-split "
                              "rule, already the reference row." % R.DEFINITIONS["R-loss"],
            "rules": {r: {"definition": R.DEFINITIONS[r], "status": R.STATUS.get(r, "post hoc"),
                          "reads": "nothing (fixed)" if r == "R-inherited" else
                                   "training logs (nothing from V or T)" if r == "R-loss" else
                                   "T" if r.startswith("oracle") else "V only"} for r in R.RULES}}


# ----------------------------------------------------------------------------- per model
def analyse_model(m: str, cells: dict, base: dict, rngs: tuple, draws: dict, curves: dict) -> dict:
    bs = D.base_scores(base, m)
    groups = D.settings_by_group(m, cells, base)
    spec = D.inherited_spec(m, groups)
    ctx_of = lambda a: {"bV": bs["V_pass"], "bT": bs["T_pass"], "inherited": spec.get(a)}  # noqa: E731
    out = {"base": bs, "inherited": spec, "loss_sidecars": D.loss_coverage(groups), "groups": {}}
    for name, approach, cands, kind in D.analysis_groups(groups, bs["V_pass"]):
        full = [D.summarize(c) for c in cands]
        ctx = ctx_of(approach)
        picks = R.apply_rules(full, ctx)
        rules = {r: R.outcome(picks[r], picks, ctx) for r in R.RULES}
        g = {"kind": kind, "approach": approach, "n_candidates": len(cands),
             "candidates": [{**f, "seeds": c["seeds"]} for f, c in zip(full, cands)],
             "flags": R.flags(full, ctx), "rules": rules,
             "selectors_disagree": len({tuple(rules[r]["key"]) for r in R.SELECTORS}) > 1}
        if len(cands) > 1:
            boot = R.bootstrap(cands, full, ctx, picks, rngs[0])
            draws[(m, name)] = {r: None if b is None else (b.pop("_regret_pass_draws"), b.pop("_regret_joint_draws"))
                                for r, b in boot.items()}
            g["bootstrap"] = boot
            curves[m] = curves.get(m, []) + [{"group": name, **row} for row in R.budget_curve(full, ctx, rngs[1])]
        out["groups"][name] = g
    if groups["edit plain"] and groups["edit + ActReg"]:
        out["matched_budget"] = R.matched_budget(groups, ctx_of, m)
    return out


def check_reference(res: dict, ref: dict) -> dict:
    """Stored select_config.json picks against R-proposed on the same six groups."""
    out = {}
    for m, mres in res["models"].items():
        out[m] = {}
        for g in sc.GROUPS:
            ours = mres["groups"].get(g, {}).get("rules", {}).get("R-proposed")
            theirs = ref.get(m, {}).get("pick", {}).get(g)
            rec = {"ours": None if ours is None else [ours["lam"], ours["lr"]],
                   "stored": None if theirs is None else [theirs["lam"], theirs["lr"]],
                   "n_candidates_ours": mres["groups"].get(g, {}).get("n_candidates"),
                   "n_settings_stored": None if theirs is None else theirs["n_settings"]}
            rec["match"] = rec["ours"] == rec["stored"]
            if ours is not None and theirs is not None:
                rec["T_neutral_absdiff"] = abs(ours["T_neutral"] - theirs["T_neutral"])
            out[m][g] = rec
    return out


# ----------------------------------------------------------------------------- aggregates
def multi_groups(res: dict) -> list:
    return [(m, n, g) for m, mres in res["models"].items() for n, g in mres["groups"].items()
            if g["kind"] == "group" and g["n_candidates"] > 1]


def summarize_rules(res: dict, draws: dict) -> dict:
    cases = multi_groups(res)
    out = {"n_groups_total": sum(len(m["groups"]) for m in res["models"].values()),
            "n_groups_multi": len(cases),
            "n_groups_single": sum(g["n_candidates"] == 1 for m in res["models"].values()
                                   for g in m["groups"].values()), "rules": {}}
    for r in R.RULES:
        rows = [(m, n, g["rules"][r], g) for m, n, g in cases if g["rules"][r] is not None]
        if not rows:
            continue
        rec = {"n_groups": len(rows), "unsafe_T": sum(x["unsafe_T"] for _, _, x, _ in rows)}
        for k in AGG:
            rec["mean_" + k] = float(np.mean([x[k] for _, _, x, _ in rows]))
        for axis in ("pass", "joint"):
            per_draw = np.mean([draws[(m, n)][r][0 if axis == "pass" else 1] for m, n, _, _ in rows], axis=0)
            rec["regret_%s_ci" % axis] = R.pct(per_draw)
        if r != "R-none":
            bb = [g["bootstrap"][r] for _, _, _, g in rows]
            rec["mean_share_full_pick"] = float(np.mean([b["share_full_pick"] for b in bb]))
            rec["mean_hit_oracle_joint"] = float(np.mean([b["hit_oracle_joint"] for b in bb]))
            rec["mean_hit_oracle_pass"] = float(np.mean([b["hit_oracle_pass"] for b in bb]))
        rec["best_T_pass"] = sum(best(g, "T_neutral", r) for _, _, _, g in rows)
        rec["best_T_joint"] = sum(best(g, "T_directive", r) for _, _, _, g in rows)
        out["rules"][r] = rec
    out["agreement"] = R.agreement([g["rules"] for _, _, g in cases])
    return out


def best(g: dict, metric: str, r: str) -> bool:
    """Is rule r (tied) best on `metric` among the V-only selectors and the reference?"""
    vals = {k: g["rules"][k][metric] for k in R.SELECTORS + ["R-inherited"] if g["rules"][k]}
    return r in vals and vals[r] >= max(vals.values()) - D.TOL


# ----------------------------------------------------------------------------- formatting
def f2(x) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.2f" % x


def f3(x) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.3f" % x


def ci(c) -> str:
    return "" if not c else " [%s, %s]" % (f2(c[0]), f2(c[1]))


def fe(x) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else "%.2e" % x


def lr_tex(lr) -> str:
    if lr is None:
        return "--"
    e = int(math.floor(math.log10(lr) + 1e-9))
    mant = lr / 10 ** e
    return "$10^{%d}$" % e if abs(mant - 1) < 1e-9 else "$%g\\times10^{%d}$" % (mant, e)


def setting_txt(x: dict) -> str:
    if x["key"] is None:
        return x["layers"]
    return "lr %g, lam %g, L %s" % (x["lr"], x["lam"], x["layers"])


def header_lines(manifest: dict) -> list:
    L = ["Command: `%s` (run from `%s`)." % (CMD, D.ROOT),
         "Input trees (read-only): main `%s` (`<model>/cells/bench__*.json`, `calib_F1/F2.json`), "
         "next `%s` (`<model>/cells/nxbench__*.json`); reference `%s`." % (D.MAIN_TREE, D.NEXT_TREE, REF_JSON),
         "Cells used per model (main/next): " + "; ".join(
             "%s %d/%d" % (m, v["main"]["n_cells"], v["next"]["n_cells"]) for m, v in manifest["models"].items()) + ". "
         "Adapter sidecars (`<tree>/<model>/adapters/<run>.json`, diag.loss_final) read for R-loss; the "
         "confirmatory tree `%s` and the S1b tree `%s` (`<model>/cells/cfT__*.json`, the alternative rules' "
         "picks scored on T) are read by the out-of-sample section." % (O.CONFIRM_TREE, O.S1B_TREE),
         "sha256: " + "; ".join("`%s` %s" % (p, h if h else "absent") for p, h in manifest["hashes"].items()) + "."]
    return L


# ----------------------------------------------------------------------------- markdown
def md_design(res: dict) -> list:
    d = res["design"]
    L = ["## DESIGN", "", "Unit: %s. %s. Safety margin delta %g on V and on T; a run is collapsed (%s) when its T "
         "neutral pass < half the base model's (rel50) or < %g (abs30); R-rewrite identity share <= %g; a candidate needs >= %d runs with both prompts. "
         "Bootstrap: k = %d runs per candidate with replacement, B = %d, numpy default_rng seed %d; %s. Budget "
         "curve: B = %d, seed %d, %s." % (
             d["unit"], d["V"], d["delta_safety"], d["collapse_definition"], d["collapse_threshold_T_pass"], d["rewrite_identity_max"],
             d["min_runs_per_candidate"], d["bootstrap"]["k_runs_per_candidate"], d["bootstrap"]["B"],
             d["bootstrap"]["seed"], d["bootstrap"]["scoring"], d["budget_curve"]["B"], d["budget_curve"]["seed"],
             d["budget_curve"]["draws"]), "",
         "The proposed rule was written after these stored runs were seen, so this comparison is in-sample for "
         "it; its prospective application in the confirmatory tree (runs_confirm, runs_confirm2) is its only "
         "out-of-sample evidence. The inherited rule is a reference row, not a competitor: it used the "
         "development split (a different information set; `calib_F1.json`: \"%s\"). The two oracles use T and "
         "are upper bounds per axis, not rules; regret is reported per axis, never blended. Gen text is present "
         "in every stored record, so the identity share needs no fallback convention. %s Loss sidecars missing "
         "per model (runs without a parseable loss_final, left out of the mean): %s." % (
             next((s["calib_rule"] for mres in res["models"].values() for s in mres["inherited"].values()
                   if "calib_rule" in s), ""), d["loss_rule_note"],
             "; ".join("%s %d of %d" % (m, v["loss_sidecars"]["n_loss_missing"], v["loss_sidecars"]["n_runs"])
                       for m, v in res["models"].items())), "",
         "| rule | reads | status | definition |", "|---|---|---|---|"]
    L += ["| %s | %s | %s | %s |" % (r, v["reads"], v["status"], v["definition"]) for r, v in d["rules"].items()]
    return L + [""]


def md_group(name: str, g: dict) -> list:
    fl = g["flags"]
    L = ["### %s: %d candidate%s (%s); safe on V %d, rewrite-ok on V %d, safe on T %d; V-only selectors %s" % (
        name, g["n_candidates"], "s" if g["n_candidates"] > 1 else "", g["kind"], fl["n_safe_V"],
        fl["n_rewrite_ok_V"], fl["n_safe_T"], "disagree" if g["selectors_disagree"] else "agree"), "",
         "| candidate | n | seeds | V pass | V joint | V unchanged | loss_final (missing) | T pass | T joint | collapsed | T unchanged | LCOM4 red (passing, scored/unscored) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in g["candidates"]:
        L.append("| %s | %d | %s | %s | %s | %s | %s (%d) | %s | %s | %s | %s | %s (%d/%d) |" % (
            setting_txt(c), c["n"], "%d-%d" % (c["seeds"][0], c["seeds"][-1]), f3(c["V_neutral"]),
            f3(c["V_directive"]), f3(c["V_unchanged"]), fe(c["loss"]), c["n_loss_missing"], f3(c["T_neutral"]),
            f3(c["T_directive"]), f3(c["collapsed"]), f3(c["unchanged"]), f3(c["lcom4"]), c["n_passing_scored"],
            c["n_passing_unscored"]))
    L += ["", "| rule | picked setting | n | loss_final | T pass [2.5, 97.5] | collapsed | T joint-win [2.5, 97.5] | unchanged | LCOM4 red | regret pass | regret joint | unsafe on T | share full pick | hit oracle joint | hit oracle pass |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.RULES:
        x = g["rules"][r]
        if x is None:
            L.append("| %s | not in candidate set | | | | | | | | | | | | | |" % r)
            continue
        b = (g.get("bootstrap") or {}).get(r) or {}
        L.append("| %s | %s | %d | %s | %s%s | %s | %s%s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r, setting_txt(x), x["n"], fe(x["loss"]), f3(x["T_neutral"]), ci(b.get("T_neutral_ci")), f3(x["collapsed"]),
            f3(x["T_directive"]), ci(b.get("T_directive_ci")), f3(x["unchanged"]), f3(x["lcom4"]),
            f3(x["regret_pass"]), f3(x["regret_joint"]), "yes" if x["unsafe_T"] else "no",
            f2(b.get("share_full_pick")), f2(b.get("hit_oracle_joint")), f2(b.get("hit_oracle_pass"))))
    return L + [""]


def md_matched(mb: dict) -> list:
    L = ["### Matched budget: edit + ActReg restricted to the plain edit's learning rates %s, one lambda at a time "
         "(%d lambdas with both rates)" % (mb["plain_lrs"], mb["n_lambdas"]), ""]
    if not mb["per_lambda"]:
        return L + ["No lambda has a stored setting at every plain-edit learning rate.", ""]
    L += ["| lambda | rule | picked | T pass | T joint | unchanged | regret pass | regret joint |", "|---|---|---|---|---|---|---|---|"]
    for lam, per in mb["per_lambda"].items():
        for r in R.RULES:
            x = per[r]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                lam, r, "--" if x is None else setting_txt(x), *(["--"] * 5 if x is None else [
                    f3(x["T_neutral"]), f3(x["T_directive"]), f3(x["unchanged"]), f3(x["regret_pass"]), f3(x["regret_joint"])])))
    L += ["", "Mean over lambdas: " + "; ".join("%s T pass %s, T joint %s, unchanged %s" % (
        r, f3(v["T_neutral"]), f3(v["T_directive"]), f3(v["unchanged"])) for r, v in mb["mean_over_lambdas"].items()), ""]
    return L


def md_summary(res: dict) -> list:
    s = res["summary"]
    L = ["## Cross-model summary (groups with more than one candidate: %d of %d; %d single-candidate groups excluded)" % (
        s["n_groups_multi"], s["n_groups_total"], s["n_groups_single"]), "",
         "| rule | groups | unsafe on T | mean T pass | mean T joint | mean unchanged | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint | mean share full pick | mean hit oracle joint | mean hit oracle pass |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, v in s["rules"].items():
        L.append("| %s | %d | %d | %s | %s | %s | %s%s | %s%s | %d | %d | %s | %s | %s |" % (
            r, v["n_groups"], v["unsafe_T"], f3(v["mean_T_neutral"]), f3(v["mean_T_directive"]), f3(v["mean_unchanged"]),
            f3(v["mean_regret_pass"]), ci(v["regret_pass_ci"]), f3(v["mean_regret_joint"]), ci(v["regret_joint_ci"]),
            v["best_T_pass"], v["best_T_joint"], f2(v.get("mean_share_full_pick")), f2(v.get("mean_hit_oracle_joint")),
            f2(v.get("mean_hit_oracle_pass"))))
    L += ["", "'best' counts groups where the rule's T outcome ties or exceeds every V-only selector's and the "
          "reference's. Regret intervals: per bootstrap draw the mean over groups, 2.5/97.5 percentiles.", "",
          "### Pick agreement (share of multi-candidate groups where both rules pick the same cell; n groups)", "",
          "| | " + " | ".join(R.PICKERS) + " |", "|---|" + "---|" * len(R.PICKERS)]
    for a in R.PICKERS:
        L.append("| %s | " % a + " | ".join("%s (%d)" % (f2(s["agreement"][a][b]["share"]), s["agreement"][a][b]["n"])
                                            for b in R.PICKERS) + " |")
    L += ["", "### Stored select_config.json against R-proposed (same six groups)", "",
          "| model | group | stored (lam, lr) | ours (lam, lr) | n settings stored / ours | match |", "|---|---|---|---|---|---|"]
    for m, per in res["select_config_check"].items():
        for g, rec in per.items():
            if rec["stored"] is None and rec["ours"] is None:
                continue
            L.append("| %s | %s | %s | %s | %s / %s | %s |" % (m, g, rec["stored"], rec["ours"], rec["n_settings_stored"],
                                                              rec["n_candidates_ours"], "ok" if rec["match"] else "CHANGED"))
    return L + [""]


def write_md(res: dict, path: str) -> None:
    L = ["# Selection rules compared on the stored grid (configuration paper)", ""] + header_lines(res["manifest"]) + [""]
    L += md_design(res)
    for m, mres in res["models"].items():
        b = mres["base"]
        L += ["## %s (%s): base V pass %s, T pass %s, V joint %s, T joint %s" % (
            NAMES[m], m, f3(b["V_pass"]), f3(b["T_pass"]), f3(b["V_joint"]), f3(b["T_joint"])), "",
              "Inherited reference settings: " + "; ".join("%s lam %g lr %g (%s)" % (a, v["lam"], v["lr"], v["source"])
                                                           for a, v in mres["inherited"].items()), ""]
        for name, g in mres["groups"].items():
            L += md_group(name, g)
        if "matched_budget" in mres:
            L += md_matched(mres["matched_budget"])
    L += md_summary(res)
    L += O.md_section(res["confirm_oos"], NAMES)
    L += LW.md_section(res["lowlr_safe"], NAMES)
    L += SP.md_section(res["splits"])
    L += TI.md_section(res["ties"])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- LaTeX and CSV
def tex_comment() -> str:
    return "%% Generated by `%s` from %s and %s (read-only); do not edit by hand.\n" % (CMD, D.MAIN_TREE, D.NEXT_TREE)


def write_tex_model(m: str, mres: dict, path: str) -> None:
    """Rows: rule, per group with more than one candidate (escalated groups included)."""
    L = [tex_comment() + "%% Columns: approach & rule & lr & lambda & layers & n & T pass & collapsed & T "
         "joint-win & unchanged & regret pass / regret joint. Single-candidate groups omitted."]
    blocks = [(n, g) for n, g in mres["groups"].items() if g["n_candidates"] > 1]
    for i, (name, g) in enumerate(blocks):
        label = APPR_TEX[g["approach"]] + (" (escalated)" if g["kind"] == "escalated" else "")
        for j, r in enumerate(R.RULES):
            x = g["rules"][r]
            cells = ["--"] * 9 if x is None else [
                lr_tex(x["lr"]), "--" if x["lam"] in (None, 0.0) else "%g" % x["lam"],
                x["layers"] if x["key"] is not None else "mean", str(x["n"]), f2(x["T_neutral"]),
                f2(x["collapsed"]), f2(x["T_directive"]), "%d\\%%" % round(100 * x["unchanged"]),
                "%s / %s" % (f2(x["regret_pass"]), f2(x["regret_joint"]))]
            L.append("%s & %s & %s \\\\" % (label if j == 0 else "", RULE_TEX[r], " & ".join(cells)))
        L.append(r"\midrule" if i < len(blocks) - 1 else r"\bottomrule")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_tex_summary(res: dict, path: str) -> None:
    s = res["summary"]
    L = [tex_comment() + "%% Columns: rule & groups & unsafe on T & mean T pass & mean T joint-win & mean "
         "unchanged & mean regret pass [2.5, 97.5] & mean regret joint [2.5, 97.5] & hit rate (oracle joint) "
         "& share full pick. Groups with more than one candidate only (%d of %d)." % (
             s["n_groups_multi"], s["n_groups_total"])]
    for r, v in s["rules"].items():
        L.append("%s & %d & %d & %s & %s & %d\\%% & %s%s & %s%s & %s & %s \\\\" % (
            RULE_TEX[r], v["n_groups"], v["unsafe_T"], f2(v["mean_T_neutral"]), f2(v["mean_T_directive"]),
            round(100 * v["mean_unchanged"]), f2(v["mean_regret_pass"]), ci(v["regret_pass_ci"]),
            f2(v["mean_regret_joint"]), ci(v["regret_joint_ci"]), f2(v.get("mean_hit_oracle_joint")),
            f2(v.get("mean_share_full_pick"))))
    L.append(r"\bottomrule")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_csv(m: str, rows: list, path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# %s; inputs %s and %s; model %s; budget curve: k candidates drawn without replacement, "
                 "%d draws, seed %d\n" % (CMD, D.MAIN_TREE, D.NEXT_TREE, m, R.B_CURVE, R.SEED))
        fh.write("group,k,rule,n_draws,n_valid,E_T_neutral,E_T_directive\n")
        for r in rows:
            fh.write("%s,%d,%s,%d,%d,%.6f,%.6f\n" % (r["group"], r["k"], r["rule"], r["n_draws"], r["n_valid"],
                                                    r["E_T_neutral"], r["E_T_directive"]))


# ----------------------------------------------------------------------------- main
def build(models: list | None = None) -> tuple:
    full_cells, full_base, manifest = D.load_full(models)
    cells, base = D.apply_split(full_cells, full_base)
    with open(REF_JSON, encoding="utf-8") as fh:
        ref = json.load(fh)
    rngs = (np.random.default_rng(R.SEED), np.random.default_rng(R.SEED))
    draws, curves = {}, {}
    res = {"command": CMD, "design": design(), "manifest": manifest, "models": {}}
    for m in models or sc.MODELS:
        res["models"][m] = analyse_model(m, cells, base, rngs, draws, curves)
    res["select_config_check"] = check_reference(res, ref)
    res["summary"] = summarize_rules(res, draws)
    res["confirm_oos"] = O.analyse({m: mres["inherited"] for m, mres in res["models"].items()})
    res["lowlr_safe"] = LW.analyse(res, R.PICKERS)
    res["splits"] = SP.analyse(models, (full_cells, full_base))
    res["ties"] = TI.analyse(res)
    return res, curves


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", default=os.path.join(HERE, "rule_compare.json"))
    ap.add_argument("--md", default=os.path.join(HERE, "rule_compare.md"))
    ap.add_argument("--gen", default=GEN)
    ap.add_argument("--csv-dir", default=HERE)
    a = ap.parse_args(argv)
    res, curves = build()
    with open(a.json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    write_md(res, a.md)
    os.makedirs(a.gen, exist_ok=True)
    for m, mres in res["models"].items():
        write_tex_model(m, mres, os.path.join(a.gen, "rule_compare_%s.tex" % m))
        write_csv(m, curves.get(m, []), os.path.join(a.csv_dir, "rule_compare_curve_%s.csv" % m))
    write_tex_summary(res, os.path.join(a.gen, "rule_compare_summary.tex"))
    LW.write_tex(res["lowlr_safe"], os.path.join(a.gen, "rule_compare_lowlr.tex"), tex_comment(), NAMES, APPR_TEX, RULE_TEX)
    SP.write_tex(res["splits"], os.path.join(a.gen, "rule_compare_hardv.tex"), tex_comment(), RULE_TEX)
    TI.write_tex(res["ties"], os.path.join(a.gen, "rule_compare_ties.tex"), tex_comment(), NAMES, APPR_TEX)
    OT.write_tex(res["confirm_oos"]["outcomes"], os.path.join(a.gen, "rule_compare_oos.tex"), tex_comment(), RULE_TEX)
    OT.write_tex_same(res["confirm_oos"]["outcomes"], os.path.join(a.gen, "rule_compare_oos_same.tex"), tex_comment(), RULE_TEX)
    for m, per in res["select_config_check"].items():
        for g, rec in per.items():
            if rec["stored"] is not None or rec["ours"] is not None:
                print("  reference %-10s %-17s stored %s ours %s %s" % (m, g, rec["stored"], rec["ours"],
                                                                        "ok" if rec["match"] else "CHANGED"))
    for r, v in res["summary"]["rules"].items():
        print("  %-13s groups %2d unsafe_T %d  T pass %.3f  T joint %.3f  regret pass %.3f joint %.3f" % (
            r, v["n_groups"], v["unsafe_T"], v["mean_T_neutral"], v["mean_T_directive"],
            v["mean_regret_pass"], v["mean_regret_joint"]))
    oos = res["confirm_oos"]
    print("  confirm tree: selected.json %s; picks scored on T %d (confirm %d, S1b %d), not scored %d; S1b settings "
          "%d scored of %d (%d cells)" % (
              "all match" if oos["all_selected_json_match"] else "MISMATCH", oos["n_picks_scored_on_T"],
              oos["n_picks_scored_by_source"]["confirm"], oos["n_picks_scored_by_source"]["s1b"],
              oos["n_picks_not_scored_on_T"], oos["n_s1b_settings_scored"], oos["n_s1b_settings"],
              sum(oos["s1b_cells"].values())))
    for r, v in oos["outcomes"]["pooled"].items():
        if v:
            print("  oos %-13s groups %2d unsafe_T %d  T pass %.3f  T joint %.3f  regret pass %.3f joint %.3f" % (
                r, v["n_groups"], v["unsafe_T"], v["mean_T_neutral"], v["mean_T_directive"],
                v["mean_regret_pass"], v["mean_regret_joint"]))
    for r in LW.THREE:
        v = res["lowlr_safe"]["pooled"][r]
        print("  lowlr-safe check %-13s unsafe_T %d  T pass %.3f  regret pass %.3f joint %.3f  agree proposed %.2f" % (
            r, v["unsafe_T"], v["mean_T_neutral"], v["mean_regret_pass"], v["mean_regret_joint"], v["agree_proposed"]))
    for n in ("swapped", "hardV"):
        print("  split %-8s picks changed: %s" % (n, {r: v["n_changed"] for r, v in res["splits"]["compare"][n]["rules"].items()}))
    print("  ties: in-sample changed %d of %d; oos changed %d of %d" % (
        res["ties"]["insample_summary"]["n_changed"], res["ties"]["insample_summary"]["n_groups"],
        res["ties"]["oos_summary"]["n_changed"], res["ties"]["oos_summary"]["n_groups"]))
    print("wrote", a.json, a.md, "tex bodies in", a.gen, "and curve CSVs in", a.csv_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
