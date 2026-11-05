"""K-A report: counts of the extractor quirk and its bound on the headline numbers. CPU only.

    python -X utf8 -m actreg2.gap_extract_report       (after gap_extract_audit and
                                                        gap_extract_bounds build/reports/compare)

Reads runs_gap/extract_audit/{scan,smoke_rescore,compare}.json and the two sandboxes' report
outputs; writes runs_gap/extract_audit/report.json and report.md.
"""
from __future__ import annotations

import json
import os
import time

from . import gap_extract_audit as A
from . import gap_extract_bounds as B

OUT = A.OUT_DIR
SRC = {"main_table": "_out/main_table.json", "RESULTS": "runs/RESULTS.json",
       "CONFIRM": "runs_confirm/CONFIRM_RESULTS.json", "CONFIRM2": "runs_confirm2/CONFIRM2_RESULTS.json",
       "effectiveness": "_out/effectiveness.json", "rule_compare": "_out/rule_compare.json",
       "k_report": "_out/k_report.json", "decide": "_out/decide.json"}
M3 = ("qwen3b", "sc2_3b", "granite3b", "qwen7b")
OOS = "confirm_oos.outcomes.same_source"


def headline_paths() -> list:
    """(label, output, path, paper value as printed) of the numbers the abstract, introduction
    and RQ answers state (NUMBERS_K.md), in that order."""
    H = [("Qwen-3B plain edit, neutral pass (main study)", "main_table", "plain_edit.neutral_pass", "0.40"),
         ("Qwen-3B plain edit, collapsed runs of 60", "main_table", "plain_edit.n_collapsed", "26"),
         ("Qwen-3B edit + ActReg, neutral pass", "main_table", "actreg_edit.neutral_pass", "0.74"),
         ("Qwen-3B edit + ActReg, collapsed runs", "main_table", "actreg_edit.n_collapsed", "1"),
         ("Qwen-3B base, neutral pass", "main_table", "base_neutral_pass", "0.59"),
         ("Qwen-3B plain LoRA, neutral pass", "main_table", "plain_lora.neutral_pass", "0.56"),
         ("Positive control: ActReg - plain edit, neutral pass", "RESULTS", "checks.1_positive_control.mean", "+0.35"),
         ("  its 95% CI low", "RESULTS", "checks.1_positive_control.ci95[0]", "0.27"),
         ("  its 95% CI high", "RESULTS", "checks.1_positive_control.ci95[1]", "0.42"),
         ("  runs with a positive difference", "RESULTS", "checks.1_positive_control.n_pos", "57"),
         ("H3: F2 task-only - prompt-only, directive joint-win", "RESULTS", "hypotheses.H3.mean", "+0.169"),
         ("H3 p", "RESULTS", "hypotheses.H3.p", "6.7e-10"),
         ("Check 2 gap (base - plain LoRA)", "RESULTS", "checks.2_f2_collapse_exists.gap", "0.03")]
    H += [("Inherited rule, ActReg - plain, %s" % m, "RESULTS", "secondary.rq3.%s.anchor.mean" % m, v)
          for m, v in (("granite3b", "+0.09"), ("sc2_3b", "+0.08"), ("qwen7b", "+0.02"))]
    for m in M3:
        for a in ("edit", "lora"):
            H.append(("Replication %s: ActReg - plain %s, T neutral pass" % (m, a), "CONFIRM",
                      "models.%s.contrasts.actreg_minus_plain_%s.T_neutral_pass.mean" % (m, a), ""))
        H.append(("Replication %s: primary tests all significant (edit)" % m, "CONFIRM",
                  "primary.%s.actreg_minus_plain_edit.significant" % m, "True"))
    H += [("Round 2 Qwen-7B: ActReg - plain edit, T neutral pass", "CONFIRM2",
           "contrasts.actreg_minus_plain_edit.T_neutral_pass.mean", "+0.29"),
          ("Round 2 Qwen-7B: ActReg - plain LoRA, T neutral pass", "CONFIRM2",
           "contrasts.actreg_minus_plain_lora.T_neutral_pass.mean", "+0.16")]
    for m, v in (("qwen3b", "+0.21"), ("granite3b", "+0.08"), ("sc2_3b", "-0.01"), ("qwen7b@2", "-0.05")):
        H.append(("Effectiveness %s: edit+ActReg joint-win - prompt only" % m, "effectiveness",
                  "models.%s.conditions.edit_actreg.delta_vs_prompt_runs.mean" % m, v))
    for m, v in (("sc2_3b", "0.89"), ("granite3b", "0.97")):
        H.append(("Unchanged neutral share, %s selected edit" % m, "effectiveness",
                  "models.%s.conditions.edit_actreg.same_as_base.same_neutral.mean" % m, v))
    for r, v in (("R-lowlr-safe", "0.622"), ("R-proposed", "0.587"), ("R-loss", "0.465")):
        H.append(("OOS same-source mean T pass, %s" % r, "rule_compare", "%s.pooled.%s.mean_T_neutral" % (OOS, r), v))
        H.append(("OOS same-source unsafe groups, %s" % r, "rule_compare", "%s.pooled.%s.unsafe_T" % (OOS, r), ""))
    H += [("OOS objective - lowest safe lr, T pass (paper: lowest safe lr better by +0.035)", "rule_compare",
           "%s.paired_vs_proposed.R-lowlr-safe.mean_delta_T_neutral" % OOS, "-0.035"),
          ("In-sample objective, mean T pass", "rule_compare", "summary.rules.R-proposed.mean_T_neutral", "0.49"),
          ("In-sample objective, unsafe groups", "rule_compare", "summary.rules.R-proposed.unsafe_T", "4"),
          ("In-sample lowest training loss, unsafe groups", "rule_compare", "summary.rules.R-loss.unsafe_T", "8")]
    H += [("Configuration prediction %s held" % k.upper(), "k_report", "held.%s" % k, "") for k in
          ("k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8")]
    return H


# Two-arm contrasts bounded as [frozen - shift_B, frozen + shift_A] (module docstring of
# gap_extract_bounds): (label, output, contrast path, arm A path, arm B path).
def contrast_paths() -> list:
    C = [("Positive control (ActReg - plain edit, neutral pass)", "main_table", None,
          "actreg_edit.neutral_pass", "plain_edit.neutral_pass")]
    for m in M3:
        for a in ("edit", "lora"):
            C.append(("Replication %s ActReg - plain %s" % (m, a), "CONFIRM",
                      "models.%s.contrasts.actreg_minus_plain_%s.T_neutral_pass.mean" % (m, a),
                      "models.%s.test.%s_actreg.T_neutral_pass" % (m, a),
                      "models.%s.test.%s_plain.T_neutral_pass" % (m, a)))
    C.append(("H3: F2 task-only - prompt only, directive joint-win", "main_table", None,
              "plain_lora.directive_joint", "base_directive_joint"))
    C.append(("Effectiveness qwen3b: edit+ActReg - prompt only, joint-win", "effectiveness", None,
              "models.qwen3b.conditions.edit_actreg.directive_joint.mean",
              "models.qwen3b.conditions.base.directive_joint.mean"))
    C.append(("Round 2 Qwen-7B ActReg - plain edit", "CONFIRM2",
              "contrasts.actreg_minus_plain_edit.T_neutral_pass.mean",
              "test.edit_actreg.T_neutral_pass", "test.edit_plain.T_neutral_pass"))
    return C


def _flat(sc: str, name: str) -> dict:
    return B.flatten(B.load(os.path.join(B.SB, sc, SRC[name])) or {})


def headline_rows() -> list:
    flats = {(sc, n): _flat(sc, n) for sc in ("frozen", "upper") for n in SRC}
    rows = []
    for label, out, path, paper in headline_paths():
        f, u = flats[("frozen", out)].get(path), flats[("upper", out)].get(path)
        num = B.numeric(f) and B.numeric(u)
        d = (u - f) if num else None
        rows.append({"label": label, "output": out, "path": path, "paper": paper, "frozen": f, "upper": u,
                     "shift": d, "changes_at_2dp": (num and "%.2f" % f != "%.2f" % u) or (not num and f != u)})
    return rows


def contrast_rows() -> list:
    rows = []
    for label, out, cpath, apath, bpath in contrast_paths():
        f, u = _flat("frozen", out), _flat("upper", out)
        sa, sb = u.get(apath, 0) - f.get(apath, 0), u.get(bpath, 0) - f.get(bpath, 0)
        est = f[cpath] if cpath else f[apath] - f[bpath]
        rows.append({"label": label, "frozen": est, "shift_A": sa, "shift_B": sb,
                     "bound": [est - sb, est + sa],
                     "upper_both": (u[cpath] if cpath else u[apath] - u[bpath])})
    return rows


def f(x, nd: int = 3) -> str:
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return str(x)
    return ("%." + str(nd) + "g" if abs(x) and abs(x) < 1e-3 else "%." + str(nd) + "f") % x


def md(res: dict) -> str:
    sc, sm = res["scan"], res["smoke"]
    tot = {k: sum(c.get(k, 0) for c in sc["per_study"].values()) for k in ("n", "empty", "noclass", "short", "raw_text")}
    L = ["# K-A: audit of the frozen extractor quirk (empty extraction)", "",
         "Generated %s by `python -X utf8 -m actreg2.gap_extract_report` (harness/); inputs: scan.json "
         "(`actreg2.gap_extract_audit`), the sandboxes and compare.json (`actreg2.gap_extract_bounds`). CPU only; the "
         "run trees were only read. The papers keep the frozen rule; this says how much it can matter." % res["generated"], "",
         "## 1. What can and cannot be checked", "",
         "Stored records keep only the EXTRACTED code (`gen` = `extract_code(text)`); the raw model text is not stored "
         "in any of the six run trees (records with raw text: %d of %d). A record hit by the quirk has `gen == \"\"`, so "
         "the empty-extraction count is an UPPER BOUND on the records the quirk hit; whether the raw text held a "
         "parseable class cannot be checked for any stored record without regenerating it (greedy decoding is "
         "deterministic on the same GPU stack; not done here, CPU only)." % (tot["raw_text"], tot["n"]), "",
         "## 2. Counts (all stored records)", "",
         "| study | records | empty extraction | share | parses, no class | short (<= 40 chars) |", "|---|---|---|---|---|---|"]
    for s, c in sc["per_study"].items():
        L.append("| %s | %d | %d | %.2f%% | %d | %d |" % (s, c["n"], c.get("empty", 0), 100 * c.get("empty", 0) / c["n"],
                                                          c.get("noclass", 0), c.get("short", 0)))
    L.append("| **all** | %d | %d | %.2f%% | %d | %d |" % (tot["n"], tot["empty"], 100 * tot["empty"] / tot["n"],
                                                           tot["noclass"], tot["short"]))
    L += ["", "By model and prompt (empty / records):", "", "| study | model | neutral | directive |", "|---|---|---|---|"]
    for (s, m), v in sorted(res["by_model_prompt"].items(), key=lambda kv: kv[0]):
        L.append("| %s | %s | %d / %d | %d / %d |" % (s, m, *v["neutral"], *v["directive"]))
    L += ["", "Groups with the most empty extractions (approach = arm without seed and lr):", "",
          "| study | model | approach | prompt | empty | records | share |", "|---|---|---|---|---|---|---|"]
    for g in res["top_groups"]:
        L.append("| %s | %s | %s | %s | %d | %d | %.3f |" % (g["study"], g["model"], g["approach"], g["prompt"],
                                                             g["empty"], g["n"], g["empty"] / g["n"]))
    ch = [r for r in sm["records"] if r["changed"]]
    L += ["", "## 3. Where the raw text exists (ClassEval smoke split, base Qwen-3B, %d records)" % len(sm["records"]), "",
          "The alternative extractor (`gap_extract_audit.alt_extract`: the frozen result if it has a class, else the first "
          "fenced block / pre-fence text / fence-stripped text from which the frozen extractor yields a class) changes %d "
          "records, all with an empty frozen extraction; all %d become scoreable; test pass changes in %d, joint-win in %d." % (
              len(ch), sum(r["alt"]["scoreable"] for r in ch), sum(r["alt"]["test_pass"] != r["frozen"]["test_pass"] for r in ch),
              sum(r["alt"]["joint"] != r["frozen"]["joint"] for r in ch)), "",
          "| id | prompt | frozen pass / joint | alternative pass / joint / mean_red |", "|---|---|---|---|"]
    for r in ch:
        L.append("| %s | %s | %s / %s | %s / %s / %s |" % (r["id"], r["prompt"], r["frozen"]["test_pass"], r["frozen"]["joint"],
                                                         r["alt"]["test_pass"], r["alt"]["joint"], f(r["alt"]["mean_red"])))
    L += ["", "## 4. Bound on the headline numbers", "",
          "Sandbox `frozen` (unchanged copy) reproduces every stored report: %s. Sandbox `upper` counts every empty "
          "extraction as test pass and joint-win (%d records). Each rate's true value under a better extractor lies "
          "between `frozen` and `upper` (or below `upper` if the recovered code fails, as all three smoke cases did)." % (
              res["reproduction"], res["n_flipped"]), "",
          "| number | paper | frozen | upper bound | shift | changes at 2 dp |", "|---|---|---|---|---|---|"]
    for r in res["headline"]:
        L.append("| %s | %s | %s | %s | %s | %s |" % (r["label"], r["paper"], f(r["frozen"]), f(r["upper"]),
                                                    f(r["shift"]) if r["shift"] is not None else "--",
                                                    "**yes**" if r["changes_at_2dp"] else "no"))
    L += ["", "Two-arm contrasts, full bound [frozen - shift of B, frozen + shift of A]:", "",
          "| contrast | frozen | shift A | shift B | bound | both arms flipped |", "|---|---|---|---|---|---|"]
    for r in res["contrasts"]:
        L.append("| %s | %s | %s | %s | [%s, %s] | %s |" % (r["label"], f(r["frozen"]), f(r["shift_A"]), f(r["shift_B"]),
                                                          f(r["bound"][0]), f(r["bound"][1]), f(r["upper_both"])))
    L += ["", "Selection decisions of the replication (confirm.decide on the selection cells): picks changed under "
          "`upper`: %d of %d." % (res["decide_changed"], res["decide_total"]), "",
          "Changed numeric fields per report (frozen vs upper, |shift| >= 0.005): " +
          "; ".join("%s %d of %d" % (k, v["big"], v["n"]) for k, v in res["per_output"].items()), "",
          ] + regen_md(res.get("regen")) + ["## 5. Side findings", ""] + ["- " + s for s in res["side_findings"]] + [""]
    return "\n".join(L)


def regen_md(rg: dict | None) -> list:
    if not rg:
        return ["CPU regeneration of the base Qwen-3B directive empties: not run.", ""]
    rows = rg["rows"]
    ctrl = [r for r in rows if r["role"] == "control"]
    emp = [r for r in rows if r["role"] == "empty"]
    L = ["### CPU regeneration of the four base Qwen-3B directive records (indicative)", "",
         "float32 on the CPU, one batch (the stored records: float16 GPU, batches of 12). Controls reproduced "
         "(regenerated frozen extraction equals the stored one): %d of %d; empty records whose regenerated text again "
         "gives an empty frozen extraction: %d of %d." % (
             sum(r["regen_frozen_equals_stored"] for r in ctrl), len(ctrl),
             sum(r["regen_frozen_equals_stored"] for r in emp), len(emp)), "",
         "| id | role | reproduces stored | frozen pass / joint | alternative scoreable / pass / joint |", "|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %s | %s | %s / %s | %s / %s / %s |" % (
            r["id"], r["role"], r["regen_frozen_equals_stored"], r["frozen"]["test_pass"], r["frozen"]["joint"],
            r["alt"]["scoreable"], r["alt"]["test_pass"], r["alt"]["joint"]))
    return L + [""]


def build() -> dict:
    with open(os.path.join(OUT, "scan.json"), encoding="utf-8") as fh:
        scan = json.load(fh)
    with open(os.path.join(OUT, "smoke_rescore.json"), encoding="utf-8") as fh:
        smoke = json.load(fh)
    with open(os.path.join(OUT, "compare.json"), encoding="utf-8") as fh:
        cmp_ = json.load(fh)
    bmp: dict = {}
    for g in scan["groups"]:
        k = "%s|%s" % (g["study"], g["model"])
        d = bmp.setdefault(k, {"neutral": [0, 0], "directive": [0, 0]})
        if g["prompt"] in d:
            d[g["prompt"]][0] += g.get("empty", 0)
            d[g["prompt"]][1] += g["n"]
    top = sorted([g for g in scan["groups"] if g.get("empty")], key=lambda g: -g["empty"])[:25]
    per = {k: {"n": v["n_leaves"], "big": sum(1 for r in v["frozen_vs_upper"] if B.numeric(r[1]) and B.numeric(r[2])
                                             and abs(r[2] - r[1]) >= 0.005)} for k, v in cmp_.items()}
    dec = cmp_["decide"]
    build_info = B.load(os.path.join(B.SB, "build.json")) or {}
    repro = {k: v["reproduces_stored"] for k, v in cmp_.items() if v["reproduces_stored"] is not None}
    return {"generated": time.strftime("%Y-%m-%d %H:%M"), "scan": {"per_study": scan["per_study"]},
            "by_model_prompt": {tuple(k.split("|")): v for k, v in bmp.items()}, "top_groups": top, "smoke": smoke,
            "reproduction": ", ".join("%s %s" % kv for kv in repro.items()),
            "n_flipped": sum(v["flipped"] for v in build_info.get("upper", {}).values()),
            "headline": headline_rows(), "contrasts": contrast_rows(), "per_output": per,
            "decide_changed": len(dec["frozen_vs_upper"]), "decide_total": dec["n_leaves"],
            "side_findings": SIDE,
            "regen": B.load(os.path.join(OUT, "regen_base_qwen3b.json"))}


SIDE = ["Reproducibility (not the quirk): the stored runs_factors/k_report.json (written 2026-11-03 14:43) is not "
        "reproduced by the current code on the current tree: 27 numeric fields differ, e.g. K3 qwen3b difference "
        "0.400 [0.278, 0.501] stored (the value NUMBERS_K.md cites for the manuscript) vs 0.363 [0.244, 0.464] now, "
        "and a K4 interval. The sandbox copy and the real tree agree exactly, so the difference is in the tree: 129 "
        "seed-702 cell files under runs_factors/*/cells were written after k_report.json. The K1-K8 verdicts are "
        "unchanged. Not investigated or fixed here.",
        "effectiveness.py's internal cross-check of the qwen3b edit+ActReg delta against CONFIRM_RESULTS fails in the "
        "upper sandbox only (exit 1 after writing its outputs); in the frozen sandbox it passes.",
        "The adapter sidecars' loss_final is the task loss only (trainer.py logs l_task), although rule_compare_rules.py "
        "and the manuscript describe the lowest-training-loss rule as including the alignment term (see K-B)."]


def main(argv: list | None = None) -> int:
    res = build()
    res_json = {**res, "by_model_prompt": {"|".join(k): v for k, v in res["by_model_prompt"].items()}}
    A.write_json(os.path.join(OUT, "report.json"), res_json)
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(md(res))
    print("wrote", os.path.join(OUT, "report.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
