"""Sensitivity of the configuration-selection rule (CPU only, read-only on the run trees).

The rule lives in select_config.py: every stored (model, approach, layers, lambda, lr)
setting is scored on the 30 validation tasks V (the first 30 of the 66 benchmark tasks);
a setting is *safe* when its mean neutral-prompt pass on V is at least the base model's
minus DELTA; among the safe settings the one with the highest directive-prompt joint-win
on V is selected (ties: smaller lambda, then smaller lr); when no setting is safe the one
with the highest V neutral pass is taken. The selection's outcome is read on the 36 test
tasks T. select_config.json is the reference output of that script.

This script imports select_config and varies, one knob at a time:
  (1) DELTA in {0, 0.025, 0.05, 0.10};
  (2) the size of V: random subsets of the 30 validation tasks (sizes 10, 15, 20, 25;
      N_RESAMPLES draws each, fixed seed), the rule applied on the subset only, the base
      model's safety reference recomputed on the same subset;
  (3) the objective: directive joint-win (the paper) versus directive pass rate.
For each variation, model and approach it reports the selected setting, whether it equals
the paper's selection (DELTA 0.05, full V, joint-win), and the selection's T outcome.

The cells are loaded through select_config.load(); only the splitting function is swapped
for one that keeps the per-task records, so that V can be subsetted. select_config.py
locates the follow-up tree at ../../runs_next, which has since moved to NEXT_TREE; that
constant is set on the imported module before loading (select_config.json is reproduced
exactly with it, see the cross-check printed by this script).

Usage (from <root>/actreg_rr): python harness/analysis/rule_sensitivity.py
Writes harness/analysis/rule_sensitivity.{json,md} and
paper/manuscript/sections/gen/rule_sensitivity.tex.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Callable

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import select_config as sc  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NEXT_TREE = r"<root>/actreg_rr_locus/runs_next"
REF_JSON = os.path.join(HERE, "select_config.json")
OUT_JSON = os.path.join(HERE, "rule_sensitivity.json")
OUT_MD = os.path.join(HERE, "rule_sensitivity.md")
OUT_TEX = os.path.join(ROOT, "paper", "manuscript", "sections", "gen", "rule_sensitivity.tex")

DELTAS = (0.0, 0.025, 0.05, 0.10)
SUBSET_SIZES = (10, 15, 20, 25)
N_RESAMPLES = 50
SEED = 20261018
PAPER = {"delta": sc.DELTA, "n_val": sc.N_VAL, "objective": "joint"}
OBJ_KEY = {"joint": "V_directive", "pass": "V_directive_pass"}
METRICS = (("neutral", "neutral", "pass"), ("directive", "directive", "joint"),
           ("directive_pass", "directive", "pass"))
TOL = 1e-9          # tolerance on the safety comparison (matters only at DELTA 0)
MODEL_NAMES = {"qwen3b": "Qwen-3B", "sc2_3b": "StarCoder2-3B",
               "granite3b": "Granite-3B", "qwen7b": "Qwen-7B"}
GROUP_NAMES = {"edit plain": "Small edit, plain", "edit + ActReg": r"Small edit, regularized",
               "LoRA plain": "LoRA, plain", "LoRA + ActReg": r"LoRA, regularized",
               "3 edits plain": "Three edits, plain",
               "3 edits + ActReg": r"Three edits, regularized"}


# ----------------------------------------------------------------------------- loading
def split_tasks(recs: list) -> tuple:
    """Per-task outcome vectors on V and on T (replaces select_config.split)."""
    def vec(rs: list) -> dict:
        return {"pass": np.array([float(r["test_pass"]) for r in rs]),
                "joint": np.array([float(r["joint"]) for r in rs])}
    return vec(recs[:sc.N_VAL]), vec(recs[sc.N_VAL:])


def load_tasks(models: list | None = None) -> tuple:
    """select_config.load() with per-task vectors: cells[key][seed][prompt] = (V, T)."""
    saved = (sc.split, sc.NEXT, sc.MODELS)
    sc.split, sc.NEXT = split_tasks, NEXT_TREE
    if models is not None:
        sc.MODELS = list(models)
    try:
        return sc.load()
    finally:
        sc.split, sc.NEXT, sc.MODELS = saved


# ----------------------------------------------------------------------------- scoring
def score_cell(cell: dict, v_idx: np.ndarray) -> dict:
    """Mean over training runs of the V (restricted to v_idx) and T outcomes.

    Mirrors select_config.summarize: each prompt is averaged over the runs that have it.
    """
    out = {"n": len(cell)}
    for name, prompt, metric in METRICS:
        vs = [float(np.mean(v[prompt][0][metric][v_idx])) for v in cell.values() if prompt in v]
        ts = [float(np.mean(v[prompt][1][metric])) for v in cell.values() if prompt in v]
        out["V_" + name] = float(np.mean(vs)) if vs else float("nan")
        out["T_" + name] = float(np.mean(ts)) if ts else float("nan")
    return out


def model_rows(cells: dict, model: str, v_idx: np.ndarray) -> list:
    """Candidate settings of one model (no saturating gate, no sham), scored on v_idx."""
    rows = []
    for key, cell in sorted(cells.items()):
        if key[0] != model or key[3] == "sat" or key[2] == "sham":
            continue
        s = score_cell(cell, v_idx)
        s["key"] = key
        rows.append(s)
    return rows


def select(rows: list, base_v_pass: float, delta: float, objective: str) -> dict:
    """Apply the rule of select_config.main() per approach group; returns group -> pick."""
    obj = OBJ_KEY[objective]
    picks = {}
    for g, pred in sc.GROUPS.items():
        cand = [r for r in rows if pred(r["key"])]
        if not cand:
            continue
        safe = [r for r in cand if r["V_neutral"] >= base_v_pass - delta - TOL]
        if safe:
            pick = max(safe, key=lambda r: (round(r[obj], 6), -r["key"][4], -r["key"][5]))
        else:
            pick = max(cand, key=lambda r: (round(r["V_neutral"], 6), -r["key"][4],
                                            -r["key"][5]))
        picks[g] = {"key": list(pick["key"]), "lam": pick["key"][4], "lr": pick["key"][5],
                    "safe": bool(safe), "n_settings": len(cand), "n_safe": len(safe),
                    "n": pick["n"], "V_neutral": pick["V_neutral"],
                    "V_directive": pick["V_directive"],
                    "V_directive_pass": pick["V_directive_pass"],
                    "T_neutral": pick["T_neutral"], "T_directive": pick["T_directive"]}
    return picks


def run_rule(cells: dict, base: dict, model: str, v_idx: np.ndarray, delta: float,
             objective: str) -> dict:
    """Score the model's settings on v_idx and select; the base reference uses v_idx too."""
    base_v = float(np.mean(base[model]["neutral"][0]["pass"][v_idx]))
    return select(model_rows(cells, model, v_idx), base_v, delta, objective)


# ----------------------------------------------------------------------------- analyses
def same_setting(a: dict | None, b: dict | None) -> bool | None:
    if a is None or b is None:
        return None
    return a["key"] == b["key"]


def with_flag(pick: dict, paper: dict | None) -> dict:
    return {**pick, "same_as_paper": same_setting(pick, paper)}


def delta_scan(cells: dict, base: dict, paper: dict) -> dict:
    """Selection per model, approach and DELTA on the full V (joint-win objective)."""
    full = np.arange(sc.N_VAL)
    out: dict = {}
    for m in paper:
        out[m] = {}
        for d in DELTAS:
            for g, pk in run_rule(cells, base, m, full, d, "joint").items():
                out[m].setdefault(g, {})[str(d)] = with_flag(pk, paper[m].get(g))
    return out


def objective_scan(cells: dict, base: dict, paper: dict) -> dict:
    """Selection per model and approach for both objectives (full V, DELTA of the paper)."""
    full = np.arange(sc.N_VAL)
    out: dict = {}
    for m in paper:
        out[m] = {}
        for objective in OBJ_KEY:
            for g, pk in run_rule(cells, base, m, full, PAPER["delta"], objective).items():
                out[m].setdefault(g, {})[objective] = with_flag(pk, paper[m].get(g))
    return out


def draw_subsets(sizes: tuple, n: int, seed: int) -> dict:
    """size -> list of n sorted index arrays into the 30 validation tasks (fixed seed)."""
    rng = np.random.default_rng(seed)
    return {k: [np.sort(rng.choice(sc.N_VAL, k, replace=False)) for _ in range(n)]
            for k in sizes}


def subset_summary(picks: list, paper: dict | None) -> dict:
    """Share of resamples selecting the paper's setting and the T distribution."""
    tn = np.array([p["T_neutral"] for p in picks])
    td = np.array([p["T_directive"] for p in picks])
    counts: dict = {}
    for p in picks:
        tag = "lam%g_lr%g" % (p["lam"], p["lr"])
        counts[tag] = counts.get(tag, 0) + 1
    same = [same_setting(p, paper) for p in picks]
    return {"n_resamples": len(picks),
            "share_paper": float(np.mean(same)) if paper is not None else float("nan"),
            "share_safe": float(np.mean([p["safe"] for p in picks])),
            "T_neutral": {"median": float(np.median(tn)), "p10": float(np.percentile(tn, 10)),
                          "p90": float(np.percentile(tn, 90))},
            "T_directive": {"median": float(np.median(td)),
                            "p10": float(np.percentile(td, 10)),
                            "p90": float(np.percentile(td, 90))},
            "selections": dict(sorted(counts.items()))}


def subset_scan(cells: dict, base: dict, paper: dict, subsets: dict) -> dict:
    """Rule applied on random subsets of V (paper DELTA and objective)."""
    out: dict = {}
    for m in paper:
        out[m] = {}
        for k, idxs in subsets.items():
            per_group: dict = {}
            for idx in idxs:
                for g, pk in run_rule(cells, base, m, idx, PAPER["delta"], "joint").items():
                    per_group.setdefault(g, []).append(pk)
            for g, picks in per_group.items():
                out[m].setdefault(g, {})[str(k)] = subset_summary(picks, paper[m].get(g))
    return out


def crosscheck(paper: dict, ref: dict) -> dict:
    """Compare the paper configuration's picks with select_config.json."""
    out: dict = {}
    for m in paper:
        out[m] = {}
        groups = set(paper.get(m, {})) | set(ref.get(m, {}).get("pick", {}))
        for g in sorted(groups):
            ours, theirs = paper.get(m, {}).get(g), ref.get(m, {}).get("pick", {}).get(g)
            rec = {"ours": None if ours is None else [ours["lam"], ours["lr"]],
                   "reference": None if theirs is None else [theirs["lam"], theirs["lr"]]}
            rec["match"] = rec["ours"] == rec["reference"]
            if ours is not None and theirs is not None:
                rec["T_neutral_absdiff"] = abs(ours["T_neutral"] - theirs["T_neutral"])
                rec["T_directive_absdiff"] = abs(ours["T_directive"] - theirs["T_directive"])
                rec["match"] = rec["match"] and rec["T_neutral_absdiff"] < 1e-9
            out[m][g] = rec
            print(f"  crosscheck {m:10s} {g:17s} ours {rec['ours']} reference "
                  f"{rec['reference']} {'OK' if rec['match'] else 'MISMATCH'}")
    return out


# ----------------------------------------------------------------------------- outputs
def count_inputs(cells: dict, base: dict) -> dict:
    n_runs = sum(len(c) for c in cells.values())
    return {"main_tree": sc.MAIN, "next_tree": NEXT_TREE, "n_settings": len(cells),
            "n_training_runs": n_runs,
            "n_cells": sum(len(v) for c in cells.values() for v in c.values()),
            "n_base_cells": sum(len(v) for v in base.values()),
            "cells_per_model": {m: sum(len(v) for k, c in cells.items() if k[0] == m
                                      for v in c.values()) for m in sc.MODELS}}


def fmt(x: float) -> str:
    return "NaN" if x != x else "%.2f" % x


def tex_cell_delta(pk: dict | None) -> str:
    if pk is None:
        return "--"
    return "%s %s" % ("same" if pk["same_as_paper"] else "changed", fmt(pk["T_neutral"]))


def tex_cell_subset(s: dict | None) -> str:
    if s is None:
        return "--"
    return "%s / %s" % (fmt(s["share_paper"]), fmt(s["T_neutral"]["median"]))


def write_tex(res: dict) -> None:
    """One row per model x DELTA, per model x objective and per model x subset size."""
    groups = list(sc.GROUPS)
    lines = []
    for i, m in enumerate(sc.MODELS):
        rows = []
        for d in DELTAS:
            rows.append((r"$\delta=%g$" % d, [tex_cell_delta(res["delta"][m].get(g, {}).get(str(d)))
                                            for g in groups]))
        rows.append(("objective: directive pass",
                     [tex_cell_delta(res["objective"][m].get(g, {}).get("pass"))
                      for g in groups]))
        for k in SUBSET_SIZES:
            rows.append((r"$|V|=%d$" % k, [tex_cell_subset(res["subset"][m].get(g, {}).get(str(k)))
                                          for g in groups]))
        for j, (label, cells) in enumerate(rows):
            head = MODEL_NAMES[m] if j == 0 else ""
            lines.append("%s & %s & %s \\\\" % (head, label, " & ".join(cells)))
        lines.append(r"\midrule" if i < len(sc.MODELS) - 1 else r"\bottomrule")
    with open(OUT_TEX, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def md_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def write_md(res: dict) -> None:
    """Markdown companion: provenance header plus the three sensitivity tables."""
    groups = list(sc.GROUPS)
    L = ["# Rule sensitivity (configuration paper, RQ1)", "",
         "Command: `%s` (run from `%s`)" % (res["command"], ROOT), "",
         "Inputs (read-only): cells `%s/<model>/cells/bench__*.json` and "
         "`%s/<model>/cells/nxbench__*.json`; reference `%s`." % (
             sc.MAIN, NEXT_TREE, REF_JSON),
         "Loaded %d settings, %d training runs, %d cells (+%d base cells); per model: %s." % (
             res["inputs"]["n_settings"], res["inputs"]["n_training_runs"],
             res["inputs"]["n_cells"], res["inputs"]["n_base_cells"],
             json.dumps(res["inputs"]["cells_per_model"])),
         "Paper configuration: DELTA %g, |V| %d, objective directive joint-win. "
         "Subsets: sizes %s, %d resamples each, numpy default_rng seed %d, the same subsets "
         "for every model; the base model's safety reference is recomputed on the subset. "
         "Safety comparison uses a %g tolerance (relevant only at DELTA 0)." % (
             PAPER["delta"], PAPER["n_val"], list(SUBSET_SIZES), N_RESAMPLES, SEED, TOL),
         "Cross-check against select_config.json: %s." % (
             "all picks match" if res["crosscheck_ok"] else "MISMATCH, see json"), ""]
    L += ["## DELTA (full V, joint-win objective)",
          "Cell: selected (lam, lr), same as paper?, T neutral pass / T directive joint-win.", ""]
    rows = []
    for m in sc.MODELS:
        for d in DELTAS:
            cells = []
            for g in groups:
                pk = res["delta"][m].get(g, {}).get(str(d))
                cells.append("--" if pk is None else "lam%g lr%g %s %s/%s" % (
                    pk["lam"], pk["lr"], "same" if pk["same_as_paper"] else "CHANGED",
                    fmt(pk["T_neutral"]), fmt(pk["T_directive"])))
            rows.append([m, "%g" % d] + cells)
    L += [md_table(["model", "DELTA"] + groups, rows), ""]
    L += ["## Objective (full V, DELTA %g)" % PAPER["delta"], ""]
    rows = []
    for m in sc.MODELS:
        for o in OBJ_KEY:
            cells = []
            for g in groups:
                pk = res["objective"][m].get(g, {}).get(o)
                cells.append("--" if pk is None else "lam%g lr%g %s %s/%s" % (
                    pk["lam"], pk["lr"], "same" if pk["same_as_paper"] else "CHANGED",
                    fmt(pk["T_neutral"]), fmt(pk["T_directive"])))
            rows.append([m, o] + cells)
    L += [md_table(["model", "objective"] + groups, rows), ""]
    L += ["## Size of V (DELTA %g, joint-win objective)" % PAPER["delta"],
          "Cell: share of resamples selecting the paper's setting; "
          "median [p10, p90] of the selection's T neutral pass.", ""]
    rows = []
    for m in sc.MODELS:
        for k in SUBSET_SIZES:
            cells = []
            for g in groups:
                s = res["subset"][m].get(g, {}).get(str(k))
                cells.append("--" if s is None else "%s; %s [%s, %s]" % (
                    fmt(s["share_paper"]), fmt(s["T_neutral"]["median"]),
                    fmt(s["T_neutral"]["p10"]), fmt(s["T_neutral"]["p90"])))
            rows.append([m, str(k)] + cells)
    L += [md_table(["model", "|V|"] + groups, rows), ""]
    L += ["Outputs: `%s`, `%s`, `%s`." % (OUT_JSON, OUT_MD, OUT_TEX)]
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main() -> None:
    cells, base = load_tasks()
    with open(REF_JSON, encoding="utf-8") as fh:
        ref = json.load(fh)
    full = np.arange(sc.N_VAL)
    paper = {m: run_rule(cells, base, m, full, PAPER["delta"], "joint") for m in sc.MODELS}
    print("cross-check of the paper configuration against", REF_JSON)
    xc = crosscheck(paper, ref)
    ok = all(r["match"] for g in xc.values() for r in g.values())
    print("cross-check:", "all picks match" if ok else "MISMATCH")
    res = {"command": "python harness/analysis/rule_sensitivity.py",
           "inputs": count_inputs(cells, base), "paper": PAPER, "deltas": list(DELTAS),
           "subset_sizes": list(SUBSET_SIZES), "n_resamples": N_RESAMPLES, "seed": SEED,
           "crosscheck_ok": ok, "crosscheck": xc,
           "delta": delta_scan(cells, base, paper),
           "objective": objective_scan(cells, base, paper),
           "subset": subset_scan(cells, base, paper,
                                 draw_subsets(SUBSET_SIZES, N_RESAMPLES, SEED))}
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    write_md(res)
    write_tex(res)
    for m in sc.MODELS:
        for g, per in res["subset"][m].items():
            print(f"  {m:10s} {g:17s} share same as paper by |V|: " + "  ".join(
                f"{k}:{s['share_paper']:.2f}" for k, s in per.items()))
    print("wrote", OUT_JSON, OUT_MD, OUT_TEX)


if __name__ == "__main__":
    main()
