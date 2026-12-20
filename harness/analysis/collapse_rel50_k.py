"""Collapsed-run counts of the configuration paper under the absolute and the relative line.

    <home>/miniconda3/envs/actreg2/python.exe -X utf8 harness/analysis/collapse_rel50_k.py

Run from <root>/actreg_rr. CPU only; reads stored cells and result files, never writes a run tree.
Writes paper/manuscript/collapse_rel50_k.json and prints one line per count.

Definitions (as in the companion paper's actreg3.collapse_def):
  abs30  a run is collapsed when its neutral pass rate is below 0.30 (the line of the first draft
         and of the replication's design);
  rel50  a run is collapsed when its neutral pass rate is below half the base model's neutral pass
         rate on the same task set: all 66 tasks, V (first 30) or T (last 36). A run exactly on the
         line is not below it (EPS).
The base rates come from the main tree's base cell (bench__base__neutral.json) of each model.

Sources:
  main study (66 tasks)         <root>/actreg_rr/runs/<model>/cells, loaded with actreg2.analysis.load_cells
                                (the frozen design's seeds), so the counts match RESULTS.json's runs;
  extraction upper bound        the same cells with every empty-extraction record counted as a pass
                                (actreg2.gap_extract_bounds.flip_upper, applied in memory);
  follow-up experiments (66)    <root>/actreg_rr_locus/runs_next/<model>/cells/nxbench*__neutral.json,
                                grouped by meta.job.cell (D1, D3, REF1, L1@5, E2.<model>.*, ...);
  replication (T, 36 tasks)     runs_confirm/CONFIRM_RESULTS.json, test.<condition>.runs.neutral_pass,
                                base = selected.base.T_neutral_pass; abs30 also checked against the
                                stored n_collapsed;
  second round, Qwen-7B (T)     runs_confirm2/qwen7b/cells/cfT*__neutral.json grouped by meta.job.cell
                                (test2.<condition>), base = CONFIRM2_RESULTS.json selected.base.
The "paper" block maps each count the manuscript reports to its key.
"""
from __future__ import annotations

import copy
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))

from actreg2 import analysis as AN  # noqa: E402
from actreg2 import design as DS  # noqa: E402
from actreg2 import gap_extract_audit as GA  # noqa: E402

MAIN = os.path.join(ROOT, "runs")
NEXT = os.environ.get("ACTREG_RR_NEXT", r"<root>/actreg_rr_locus/runs_next")
CONFIRM = os.path.join(ROOT, "runs_confirm", "CONFIRM_RESULTS.json")
CONFIRM2 = os.path.join(ROOT, "runs_confirm2", "CONFIRM2_RESULTS.json")
OUT = os.path.join(ROOT, "paper", "manuscript", "collapse_rel50_k.json")
MODELS = ("qwen3b", "sc2_3b", "granite3b", "qwen7b")
N_V = 30
ABS = 0.30
REL = 0.5
EPS = 1e-9
ARMS = {"edit_plain": ("F1", "task", None), "edit_actreg": ("F1", "probe", "sel"),
        "edit_sham": ("F1", "sham", "sel"), "lora_plain": ("F2", "task", None),
        "lora_actreg": ("F2", "probe", "sel")}


def base_pass() -> dict[str, float]:
    """'model/set' -> base neutral pass on all 66 tasks, V (first 30) and T (last 36)."""
    out = {}
    for m in MODELS:
        with open(os.path.join(MAIN, m, "cells", "bench__base__neutral.json"), encoding="utf-8") as f:
            ok = [bool(r["test_pass"]) for r in json.load(f)["recs"]]
        out[m + "/all"], out[m + "/V"], out[m + "/T"] = (float(np.mean(ok)), float(np.mean(ok[:N_V])),
                                                       float(np.mean(ok[N_V:])))
    return out


def counts(vals: list[float], base: float) -> dict:
    """n, mean and both collapse counts of a list of per-run neutral pass rates."""
    return {"n": len(vals), "mean_pass": round(float(np.mean(vals)), 4) if vals else None,
            "abs30": int(sum(v < ABS for v in vals)),
            "rel50": int(sum(v < REL * base - EPS for v in vals)),
            "rel50_line": round(REL * base, 4)}


def main_study(base: dict) -> dict:
    """Main study, 66 tasks: every (model, arm) of the frozen design."""
    fz = DS.load_frozen()
    out = {}
    for m in MODELS:
        c = AN.load_cells(m, fz)
        for name, (fam, obj, gate) in ARMS.items():
            v = AN.series(c, fam, obj, gate, "neutral", "pass")
            if v:
                out["main.%s.%s" % (m, name)] = counts(list(v.values()), base[m + "/all"])
    return out


def extract_upper(base: dict) -> dict:
    """Qwen-3B plain edit of the main study with every empty extraction counted as a pass."""
    fz = DS.load_frozen()
    seeds = sorted(AN.series(AN.load_cells("qwen3b", fz), "F1", "task", None, "neutral", "pass"))
    vals = []
    for s in seeds:
        p = os.path.join(MAIN, "qwen3b", "cells",
                         "bench__qwen3b__F1__task__nogate__lam0__lr0.001__s%d__neutral.json" % s)
        with open(p, encoding="utf-8") as f:
            recs = copy.deepcopy(json.load(f)["recs"])
        vals.append(float(np.mean([True if GA.flag(r) == "empty" else bool(r["test_pass"]) for r in recs])))
    return {"extract_upper.main.qwen3b.edit_plain": counts(vals, base["qwen3b/all"])}


def next_cells(base: dict) -> dict:
    """Follow-up experiments, 66 tasks, grouped by cell id."""
    g: dict = defaultdict(list)
    for m in MODELS:
        for p in glob.glob(os.path.join(NEXT, m, "cells", "nxbench__*__neutral.json")):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            job = d["meta"]["job"]
            if job.get("arm") == "base" or str(job.get("cell", "")).endswith("BASE"):
                continue
            g[(m, job["cell"])].append(float(d["summary"]["pass"]))
    return {"next.%s.%s" % (m, c): counts(v, base[m + "/all"]) for (m, c), v in sorted(g.items())}


def confirm(base: dict) -> dict:
    """Pre-specified replication, T: every test condition of every model."""
    with open(CONFIRM, encoding="utf-8") as f:
        R = json.load(f)
    out = {}
    for m, r in R["models"].items():
        bt = float(r["selected"]["base"]["T_neutral_pass"])
        assert abs(bt - base[m + "/T"]) < 1e-9, (m, bt, base[m + "/T"])
        for a, t in r["test"].items():
            c = counts([float(x) for x in t["runs"]["neutral_pass"].values()], bt)
            assert c["abs30"] == t["n_collapsed"], (m, a)
            out["confirm.%s.%s" % (m, a)] = c
    return out


def confirm2() -> dict:
    """Second round on Qwen-7B, T: test conditions from the stored cells."""
    with open(CONFIRM2, encoding="utf-8") as f:
        R = json.load(f)
    bt = float(R["selected"]["base"]["T_neutral_pass"])
    g: dict = defaultdict(list)
    for p in glob.glob(os.path.join(os.path.dirname(CONFIRM2), R["selected"]["model"], "cells",
                                    "cfT*__neutral.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        cell = str(d["meta"]["job"].get("cell", ""))
        if cell.startswith("test2."):
            g[cell[6:]].append(float(d["summary"]["pass"]))
    return {"confirm2.qwen7b.%s" % a: counts(v, bt) for a, v in sorted(g.items())}


# Each count the manuscript reports -> where it is and the key above.
PAPER = [
    ("01 intro; tab:transfer; supp_threats; supp_extract: Qwen-3B plain edit, main study, of 60",
     "main.qwen3b.edit_plain"),
    ("tab:transfer: StarCoder2 plain edit, of 24", "main.sc2_3b.edit_plain"),
    ("tab:transfer: Granite plain edit, of 24", "main.granite3b.edit_plain"),
    ("tab:transfer: Qwen-7B plain edit, of 24", "main.qwen7b.edit_plain"),
    ("supp_rq1 sec:grid: regularized edit lr 1e-3, of 60", "main.qwen3b.edit_actreg"),
    ("supp_rq1 sec:grid: plain LoRA lr 3e-4, of 60", "main.qwen3b.lora_plain"),
    ("supp_extract; supp_threats: Qwen-3B plain edit under the extraction upper bound",
     "extract_upper.main.qwen3b.edit_plain"),
    ("04 sec:lr-sens; supp_rq1: plain LoRA lr 1e-3, of 12", "next.qwen3b.D1"),
    ("supp_rq1: plain edit lr 3e-4, of 12", "next.qwen3b.D3"),
    ("supp_rq1: regularized edit lr 3e-4, of 12", "next.qwen3b.D4"),
    ("supp_rq1: plain edit lr 1e-3 (reference), of 12", "next.qwen3b.REF1"),
    ("supp_rq1 sec:layer: regularized edit at layer 15, of 6", "next.qwen3b.L2@15"),
    ("supp_rq1 sec:layer: plain edit at layer 5, of 6", "next.qwen3b.L1@5"),
    ("tab:grid: cell (model, T|P1|P3|P10, lr), of 5", "next.<model>.E2.<model>.<arm>.<lr>"),
    ("06 sec:confirm-res-test; supp_rq23: StarCoder2 plain edit, of 20", "confirm.sc2_3b.edit_plain"),
    ("supp_rq23: StarCoder2 plain LoRA, of 20", "confirm.sc2_3b.lora_plain"),
    ("supp_rq23: Qwen-3B regularized LoRA, of 20", "confirm.qwen3b.lora_actreg"),
    ("06 RQ3 answer: Qwen-7B regularized edit, of 20", "confirm.qwen7b.edit_actreg"),
    ("supp_rq23: regularized edit on the three 3B models, of 60",
     "confirm.{qwen3b,sc2_3b,granite3b}.edit_actreg"),
    ("tab:confirm-test (gen/confirm_test.tex, fill_confirm.py)", "confirm.*"),
    ("tab:confirm2 (gen/confirm2_test.tex, fill_confirm2.py)", "confirm2.qwen7b.*"),
]


def main() -> int:
    base = base_pass()
    res = {"definitions": {"abs30": "neutral pass < %.2f" % ABS,
                           "rel50": "neutral pass < %.1f x base model's neutral pass, same task set" % REL},
           "base": base, "rel50_line": {k: REL * v for k, v in base.items()}}
    for part in (main_study(base), extract_upper(base), next_cells(base), confirm(base), confirm2()):
        res.update({"counts": {**res.get("counts", {}), **part}})
    res["paper"] = [{"where": w, "key": k} for w, k in PAPER]
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    for k, v in res["counts"].items():
        flag = "" if v["abs30"] == v["rel50"] else "  *"
        print("%-48s n=%-3d mean=%.3f abs30=%-3d rel50=%-3d line=%.3f%s" % (
            k, v["n"], v["mean_pass"], v["abs30"], v["rel50"], v["rel50_line"], flag))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
