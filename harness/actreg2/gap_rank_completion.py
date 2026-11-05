"""Completion report of gap study G3 (runs_gap/rank/ADDENDUM_completion.md, tag rank-completion-v1).

The analysis is the frozen report's (`gap_rank_report.evaluate`), unchanged, read with the
reproduction gate's fail action applied in full: K's rank-8 cells are not read; the r8 trainings and
T cells rerun in this study's tree are, in every contrast (`reading(gate, rerun_r8=True)`). Added:
K's stored r8 values beside the rerun ones (per cell and seed: T neutral pass, T directive joint,
final edit norm, the gate's per-task agreement counts), and every verdict and interval of the
earlier report (report.json) beside the new one, with the verdicts that changed. CPU only. Writes
`--out` (.json) and the .md beside it, refusing to overwrite either.

    python -m actreg2.gap_rank_completion --out ../runs_gap/rank/report_completion.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import factors_jobs as J
from . import gap_rank_jobs as G
from . import gap_rank_repro as GP
from . import gap_rank_report as GRR

ADDENDUM, TAG = "runs_gap/rank/ADDENDUM_completion.md", "rank-completion-v1"


def _read(p: str) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def r8_trainings() -> list:
    return [J.FTrain(c.model, c.spec, s) for c in G.cells() if c.rank == 8 for s in c.seeds]


def new_paths(t: J.FTrain) -> dict:
    o = GRR.out_dir()
    return {"sidecar": os.path.join(o, t.model, "sidecars", t.key + ".json"),
            "cells": {pr: os.path.join(o, t.model, "cells", J.FEval(t.model, t, pr, "T").key + ".json")
                      for pr in J.PROMPTS}}


def missing_r8() -> list:
    """Every r8 sidecar or T cell absent from the new tree (the completion run must have made them)."""
    out = []
    for t in r8_trainings():
        p = new_paths(t)
        out += [x for x in [p["sidecar"], *p["cells"].values()] if not os.path.isfile(x)]
    return out


def _norm(side: dict) -> float:
    d = side["diag"]
    return float(d["points"][str(d["steps"])]["edit_norm"])


def k_beside() -> dict:
    """Per r8 training K holds: K's stored values beside the rerun ones (not used in any contrast)."""
    rows = {}
    for t in r8_trainings():
        if not os.path.isfile(G.shared_sidecar(t)):
            rows[t.key] = {"K": None, "note": "not a K cell (trained in this study)"}
            continue
        p = new_paths(t)
        new_s, k_s = _read(p["sidecar"]), _read(G.shared_sidecar(t))
        row = {"training": GP.compare_training(new_s, k_s), "K": {"edit_norm": _norm(k_s)},
               "rerun": {"edit_norm": _norm(new_s)}, "cells": {}}
        for pr, field in (("neutral", "test_pass"), ("directive", "joint")):
            e = J.FEval(t.model, t, pr, "T")
            new_r, k_r = _read(p["cells"][pr])["recs"], _read(G.shared_cell(e))["recs"]
            name = "T_neutral_pass" if pr == "neutral" else "T_directive_joint"
            row["K"][name] = float(np.mean([bool(r[field]) for r in k_r]))
            row["rerun"][name] = float(np.mean([bool(r[field]) for r in new_r]))
            row["cells"][pr] = GP.compare_cell(new_r, k_r, pr)
        rows[t.key] = row
    return rows


# =========================================================================== old vs new
def _iv(d: dict) -> dict:
    return {k: d.get(k) for k in ("value", "lo", "hi", "level")}


def contrasts(res: dict) -> dict:
    """Every verdict-bearing or descriptive contrast as {name: {value, lo, hi, level, verdict}}."""
    out = {}
    for m, p in res["R2"]["per_model"].items():
        for a, d in p["by_arm"].items():
            out["R2 %s - base" % a] = {**_iv(d), "verdict": d["verdict"], "role": d["role"]}
    for k in ("R3", "R4"):
        for m, p in res[k]["per_model"].items():
            for r, d in p["by_rank"].items():
                out["%s %s %s - r8" % (k, m, r)] = {**_iv(d), "verdict": d["verdict"]}
    for m, p in res["R3"]["neighbour"].items():
        for r, d in p["by_rank"].items():
            out["R3 neighbour %s@%s %s - r8 (exploratory)" % (m, p["rate"], r)] = _iv(d)
    for pf in ("neutral_pass", "directive_joint"):
        for name, d in res["scale_arm"][pf].items():
            out["scale arm %s %s" % (pf, name)] = _iv(d)
        for name, d in res["R1_descriptive"][pf].items():
            out["R1 %s %s" % (pf, name)] = _iv(d)
    fall = res["R5"]["prediction_b"]["spearman_norm_neutral_pass"]
    out["R5(b) Spearman(edit norm, T neutral pass), qwen3b cells"] = {
        **(_iv(fall) if fall else {"value": None}), "verdict": res["R5"]["verdict"]}
    return out


def compare(old: dict, new: dict) -> dict:
    co, cn = contrasts(old), contrasts(new)
    rows = {k: {"old": co.get(k), "new": cn.get(k)} for k in list(cn) + [k for k in co if k not in cn]}
    changed = [k for k, v in rows.items() if v["old"] and v["new"] and "verdict" in v["new"]
               and v["old"].get("verdict") != v["new"].get("verdict")]
    combined = {k: {"old": old["verdicts"][k], "new": new["verdicts"][k]} for k in new["verdicts"]}
    return {"combined": combined, "combined_changed": [k for k, v in combined.items() if v["old"] != v["new"]],
            "contrasts": rows, "contrast_verdicts_changed": changed,
            "r5a_manipulation_check": {"old": old["R5"]["manipulation_check_a"]["passed"],
                                       "new": new["R5"]["manipulation_check_a"]["passed"]},
            "scale_arm_manipulation_check": {"old": old["scale_arm"]["manipulation_check"],
                                             "new": new["scale_arm"]["manipulation_check"]}}


# =========================================================================== markdown
def _f(x) -> str:
    return "-" if x is None else "%+.3f" % x


def _ivs(d) -> str:
    if not d or d.get("value") is None:
        return "-"
    if d.get("lo") is None:
        return _f(d["value"])
    return "%s [%s, %s]" % (_f(d["value"]), _f(d["lo"]), _f(d["hi"]))


def markdown(res: dict) -> str:
    cmp_ = res["completion"]["comparison"]
    L = ["# G3 rank study: completion report (fail action applied in full)", "",
         "Addendum: %s (tag %s). K's r8 cells are not read; the rerun r8 cells are in every contrast. "
         "Gate: %s. Order check: %s." % (ADDENDUM, TAG, res["gate"], res["order_check"]["identical"]), "",
         "| prediction | earlier report | completion |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (k, v["old"], v["new"]) for k, v in cmp_["combined"].items()]
    L += ["", "Combined verdicts changed: %s. Contrast verdicts changed: %s."
          % (cmp_["combined_changed"] or "none", cmp_["contrast_verdicts_changed"] or "none"), "",
          "| contrast | level | earlier: value [interval] | verdict | completion: value [interval] | verdict |",
          "|---|---|---|---|---|---|"]
    for k, v in cmp_["contrasts"].items():
        o, n = v["old"] or {}, v["new"] or {}
        L.append("| %s | %s | %s | %s | %s | %s |" % (k, n.get("level") or o.get("level") or "-", _ivs(o),
                                                       o.get("verdict", "-"), _ivs(n), n.get("verdict", "-")))
    L += ["", "| cell | seeds | scale | T neutral pass | T directive joint | edit norm |", "|---|---|---|---|---|---|"]
    for name, r in res["cells"].items():
        en = "-" if r["edit_norm"] is None else "%.4g" % r["edit_norm"]
        L.append("| %s | %s | %g | %.3f | %.3f | %s |" % (name, r["seeds"], r["scale"], r["T_neutral_pass"],
                                                         r["T_directive_joint"], en))
    L += ["", "K's stored r8 values beside the rerun ones (not in any contrast):", "",
          "| training | K neutral pass | rerun | K directive joint | rerun | K edit norm | rerun | "
          "order same | loss max rel diff | neutral pass agree | directive joint agree |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, r in res["completion"]["k_r8_beside"].items():
        if r.get("K") is None:
            L.append("| %s | %s |" % (key, r["note"]) + " |" * 9)
            continue
        k, n, tr, c = r["K"], r["rerun"], r["training"], r["cells"]
        L.append("| %s | %.3f | %.3f | %.3f | %.3f | %.4g | %.4g | %s | %.2g | %d/36 | %d/36 |" % (
            key, k["T_neutral_pass"], n["T_neutral_pass"], k["T_directive_joint"], n["T_directive_joint"],
            k["edit_norm"], n["edit_norm"], tr["order_head_identical"], tr["loss_max_rel_diff"],
            c["neutral"]["pass_agree"], c["directive"]["joint_agree"]))
    L += ["", "Manipulation checks: R5(a) %s; scale arm %s." % (cmp_["r5a_manipulation_check"],
                                                              cmp_["scale_arm_manipulation_check"]["new"]),
          "Exploratory: the +-0.05 lines, the neighbour contrasts, R1, the scale arm and the secondary outcomes. "
          "sc2_3b's R3/R4 are read in an already-unsafe regime. Full intervals are in the JSON."]
    return "\n".join(L) + "\n"


# =========================================================================== main
def build(old_path: str) -> dict:
    gate = GRR.gate_record()
    miss = missing_r8()
    if miss:
        raise SystemExit("REFUSING: the rerun r8 files are missing from the new tree: %s" % miss)
    with GRR.reading(gate, rerun_r8=True):
        res = GRR.evaluate(gate)
    old = _read(old_path)
    res["completion"] = {"addendum": ADDENDUM, "tag": TAG, "rerun_r8": True,
                         "k_r8_beside": k_beside(), "old_report": os.path.abspath(old_path),
                         "comparison": compare(old, res)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", default=os.path.join(G.GAP_OUT, "report.json"))
    a = ap.parse_args(argv)
    res = build(a.old)
    from . import k_report_md as MD
    res["inputs"]["harness_commit"] = MD.commit()
    GRR._write_new(a.out, json.dumps(res, indent=1))
    GRR._write_new(os.path.splitext(a.out)[0] + ".md", markdown(res))
    for k, v in res["completion"]["comparison"]["combined"].items():
        print(k, "earlier:", v["old"], "completion:", v["new"])
    print("contrast verdicts changed:", res["completion"]["comparison"]["contrast_verdicts_changed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
