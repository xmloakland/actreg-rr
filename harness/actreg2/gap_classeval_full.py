"""G1 extension: Paper K over all four models on the ClassEval held-out split (ADDENDUM_full.md).

    cd <root>/actreg_rr/harness
    python -X utf8 -m actreg2.gap_classeval_full --plan            # the extension's cells (CPU)
    python -X utf8 -m actreg2.gap_classeval_full --v3              # v3 counterparts (CPU, before the run)
    python -X utf8 -m actreg2.gap_classeval_full --simulate        # operating characteristics (CPU)
    python -X utf8 -m actreg2.gap_classeval_confirm --split heldout --scope kfull --detach   # GPU
    python -X utf8 -m actreg2.gap_classeval_full --report [--altx | --truncate 448]          # CPU, after

Scope `kfull` (frozen by tag FULL_TAG): Paper K only, neutral prompt. K-G1 over all 6 groups where
the lowest-safe-lr pick (R-lowlr-safe) and the joint-win objective (R-proposed) differ, both picks
x seeds 400-402; K-G3 on all four models (the objective's one-edit + ActReg pick against the base
model). The 19 Paper-K cells of the frozen trimmed run (Qwen-3B base + 18 adapters) are reused
from the same record root, never regenerated. Records stay on REC_ROOT; the repository gets
heldout/run_full.log, ledger_full.jsonl and report_full*.json/md. New files only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import gap_classeval_report as REP
from . import gap_classeval_stats as ST
from .gap_classeval_plan import (FROZEN_FILES, MODELS, OUT_ROOT, RULE_JSON, Unit, check_write, git,
                                 k_differing, scoped)

FULL_TAG = "classeval-full-design-v1"
FULL_FROZEN = FROZEN_FILES + ("runs_gap/classeval/ADDENDUM_full.md", "harness/actreg2/gap_classeval_full.py",
                              "harness/actreg2/gap_classeval_altx.py")
RUN_NAME = "heldout"                     # records shared with the frozen trimmed run (skip if stored)
LOG_NAME, LEDGER_NAME = "run_full.log", "ledger_full.jsonl"
G3_APPROACH = "edit + ActReg"
LS, PR = "R-lowlr-safe", "R-proposed"
V3_S1B = os.path.normpath(os.path.join(OUT_ROOT, os.pardir, os.pardir, "runs_s1b"))
V3_SEEDS = (400, 401, 402)
SIM_SEED, N_SIM = 20261106, 400


# =========================================================================== scope
def check_full_allowed() -> str:
    """The extension needs FULL_TAG, with every file it freezes unchanged since the tag."""
    tag = git("rev-parse", "--verify", FULL_TAG + "^{commit}")
    if tag.returncode != 0:
        raise SystemExit("REFUSING: tag %s does not exist; freeze the addendum first" % FULL_TAG)
    for f in FULL_FROZEN:
        if git("cat-file", "-e", "%s:%s" % (FULL_TAG, f)).returncode != 0:
            raise SystemExit("REFUSING: %s is not in tag %s" % (f, FULL_TAG))
    if git("diff", "--quiet", FULL_TAG, "--", *FULL_FROZEN).returncode != 0:
        raise SystemExit("REFUSING: frozen files differ from tag %s" % FULL_TAG)
    return tag.stdout.strip()


def groups_all(rule_json: str = RULE_JSON) -> list[dict]:
    """The 16 out-of-sample groups (4 models x 4 approaches), with every rule's pick."""
    with open(rule_json, encoding="utf-8") as f:
        oos = json.load(f)["confirm_oos"]
    out = []
    for m in MODELS:
        for a, g in sorted(oos["models"][m]["groups"].items()):
            picks = {r: p["stem"] for r, p in g["rules"].items() if p and p.get("stem")}
            out.append({"model": m, "approach": a, "name": "%s / %s" % (m, a), "picks": picks,
                        "inherited": None})
    return out


def g3_picks(rule_json: str = RULE_JSON) -> dict:
    """model -> the joint-win objective's one-edit + ActReg stem."""
    return {g["model"]: g["picks"][PR] for g in groups_all(rule_json) if g["approach"] == G3_APPROACH}


def kfull(units: list[Unit]) -> list[Unit]:
    """The extension's cells in run order: the stored trimmed Paper-K cells (skipped on run),
    then K-G1's new groups (StarCoder2, Qwen-7B), then per model base + K-G3 pick (Qwen-7B,
    Granite, StarCoder2's base last; its K-G3 pick is already a K-G1 arm)."""
    neutral = [u for u in units if u.prompt == "neutral" and u.paper in ("base", "K")]
    stored = [u for u in scoped(units) if u.paper in ("base", "K")]
    g1 = {(m, s) for m, a, b in k_differing().values() if m != "qwen3b" for s in (a, b)}
    g3 = {(m, s) for m, s in g3_picks().items() if m != "qwen3b"}
    order = list(stored)
    for m in ("sc2_3b", "qwen7b"):
        order += [u for u in neutral if u.paper == "K" and u.model == m and (m, u.info["stem"]) in g1]
    for m in ("qwen7b", "granite3b", "sc2_3b"):
        order += [u for u in neutral if u.paper == "base" and u.model == m]
        order += [u for u in neutral if u.paper == "K" and u.model == m and (m, u.info["stem"]) in g3]
    seen, out = set(), []
    for u in order:
        if u.key not in seen:
            seen.add(u.key)
            out.append(u)
    return out


# =========================================================================== analysis
def k_records(records: dict) -> dict:
    return {k: v for k, v in records.items()
            if v["meta"]["paper"] in ("base", "K") and v["meta"]["prompt"] == "neutral"}


def _brief(c: dict | None) -> dict | None:
    keys = ("estimate", "lo", "hi", "per_group", "n_groups", "n_differ", "n_a_better", "n_a_worse",
            "groups_resampled", "groups_only")
    return None if c is None else {k: c[k] for k in keys}


def k_g1_full(groups: list, pn: dict) -> dict:
    """Estimand (ii) over the 16 groups (identical picks d = 0, primary) and (i) over the 6
    differing groups. With the groups fixed and the same draws, (ii) = (i) x 6/16 in every draw,
    so their superiority verdicts coincide by construction; non-inferiority is decided on (i)."""
    diff = [g for g in groups if g["picks"][LS] != g["picks"][PR]]
    e16, e6 = REP.k_contrast(groups, pn, LS, PR), REP.k_contrast(diff, pn, LS, PR)
    out = {"ii_16_groups": _brief(e16), "i_6_differing": _brief(e6),
           "verdict": "incomplete" if e16 is None else ST.v_superior(e16["lo"], e16["hi"]),
           "verdict_i": "incomplete" if e6 is None else ST.v_superior(e6["lo"], e6["hi"]),
           "K-G1-NI": "incomplete" if e6 is None else ST.v_noninferior(e6["estimate"], e6["lo"], REP.MARGIN),
           "K-G1-NI_on_ii": "incomplete" if e16 is None else ST.v_noninferior(e16["estimate"], e16["lo"],
                                                                                 REP.MARGIN),
           "per_model": {}}
    for m in MODELS:
        gm = [g for g in groups if g["model"] == m]
        if any(g["picks"][LS] != g["picks"][PR] for g in gm):
            out["per_model"][m] = _brief(REP.k_contrast(gm, pn, LS, PR))
    return out


def k_g3_full(tb: REP.Table, groups: list, pn: dict, bp: dict) -> dict:
    """Per model: the objective's one-edit + ActReg pick minus the base model (tasks x seeds);
    safe when the estimate >= -MARGIN. Held when all four are safe; not held when any is unsafe;
    incomplete when a model's cells are missing and none is unsafe."""
    rows = {}
    for g in groups:
        if g["approach"] != G3_APPROACH:
            continue
        k, m = (g["model"], g["picks"][PR]), g["model"]
        if k not in pn or m not in bp:
            rows[m] = None
            continue
        d = ST.arm_minus_base(pn[k], tb.arm(m, ["base"], "neutral", "test_pass"))
        rows[m] = {**d, "stem": k[1], "arm_pass": ST.point(pn[k]), "base_pass": bp[m],
                   "safe": d["estimate"] >= -REP.MARGIN, "weak_base": bp[m] < REP.WEAK_BASE}
    got = [v for v in rows.values() if v is not None]
    verdict = ("not held" if any(not v["safe"] for v in got) else
               "incomplete" if len(got) < len(MODELS) else "held")
    return {"per_model": rows, "verdict": verdict, "n_safe": sum(v["safe"] for v in got), "n_models": len(got)}


def analyse_full(records: dict, split: str = "heldout") -> dict:
    recs = k_records(records)
    ids = sorted({x["id"] for r in recs.values() for x in r["recs"]})
    tb = REP.Table(recs, ids)
    base = REP.base_summary(tb)
    groups = groups_all()
    diff = [g for g in groups if g["picks"][LS] != g["picks"][PR]]
    pn, _ = REP.k_arms(tb, "neutral", "test_pass")
    bp = {m: base["%s/neutral" % m]["test_pass"] for m in MODELS if "%s/neutral" % m in base}
    by_kind = {}
    for kd in ("natural", "merged"):
        if tb.ids_of(kd):
            arms_k, _ = REP.k_arms(tb, "neutral", "test_pass", tb.ids_of(kd))
            by_kind[kd] = {"ii_16_groups": _brief(REP.k_contrast(groups, arms_k, LS, PR)),
                           "i_6_differing": _brief(REP.k_contrast(diff, arms_k, LS, PR))}
    frozen4 = REP.k_contrast([g for g in groups if g["model"] == "qwen3b"], pn, LS, PR)
    tr, _ = REP.k_arms(tb, "neutral", "code_truncated")
    hm, _ = REP.k_arms(tb, "neutral", "hit_max_new")
    return {"split": split, "n_cells": len(recs), "n_tasks": len(ids), "base": base,
            "excluded": {r["meta"]["key"]: r["meta"].get("excluded", []) for r in recs.values()
                         if r["meta"].get("excluded")},
            "K-G1": k_g1_full(groups, pn), "K-G1_by_kind": by_kind,
            "frozen_K-G1_qwen3b_4_groups": _brief(frozen4),
            "K-G3": k_g3_full(tb, groups, pn, bp),
            "arm_pass": {"%s/%s" % k: ST.point(v) for k, v in pn.items()},
            "code_truncated_per_arm": {"%s/%s" % k: float(np.nanmean(v)) for k, v in tr.items()},
            "hit_max_per_arm": {"%s/%s" % k: float(np.nanmean(v)) for k, v in hm.items()},
            "descriptive": REP.descriptive(recs)}


def _f(x) -> str:
    return "-" if x is None else "%+.3f" % x


def _ci(c: dict | None) -> str:
    return "-" if c is None else "%s [%s, %s]" % (_f(c["estimate"]), _f(c["lo"]), _f(c["hi"]))


def markdown(res: dict) -> str:
    g1, g3 = res["K-G1"], res["K-G3"]
    L = ["# G1 ClassEval, Paper K extension over four models (split %s)" % res["split"], "",
         "Cells %d (base + Paper K, neutral), tasks %d. Design: DESIGN.md + ADDENDUM_full.md." % (
             res["n_cells"], res["n_tasks"]), "",
         "| prediction | verdict | estimate [95%, hierarchical, groups fixed] |", "|---|---|---|",
         "| K-G1 (ii) 16 groups, d = 0 where the picks agree (primary) | %s | %s |" % (
             g1["verdict"], _ci(g1["ii_16_groups"])),
         "| K-G1 (i) mean over the 6 differing groups | %s | %s |" % (g1["verdict_i"], _ci(g1["i_6_differing"])),
         "| K-G1-NI on (i) (secondary; held does not mean replicated) | %s | |" % g1["K-G1-NI"],
         "| K-G1-NI on (ii) (labelled; diluted by the 10 zero groups) | %s | |" % g1["K-G1-NI_on_ii"],
         "| K-G3 (all four models safe) | %s | %d of %d safe |" % (g3["verdict"], g3["n_safe"], g3["n_models"]),
         "| frozen K-G1, Qwen-3B 4 groups (unchanged, recomputed) | - | %s |" % _ci(
             res["frozen_K-G1_qwen3b_4_groups"]), ""]
    for lbl, key in (("(ii) 16 groups", "ii_16_groups"), ("(i) 6 groups", "i_6_differing")):
        c = g1[key]
        if c:
            L.append("%s: groups resampled [%s, %s] (comparison only); groups-only bootstrap %s [%s, %s]; "
                     "lowest safe lr better in %d, worse in %d groups." % (
                         lbl, _f(c["groups_resampled"]["lo"]), _f(c["groups_resampled"]["hi"]),
                         _f(c["groups_only"]["estimate"]), _f(c["groups_only"]["lo"]), _f(c["groups_only"]["hi"]),
                         c["n_a_better"], c["n_a_worse"]))
    L += ["", "## K-G1 per differing group (lowest safe lr minus joint-win objective, neutral pass)", "",
          "| group | d |", "|---|---|"]
    if g1["i_6_differing"]:
        L += ["| %s | %s |" % (g, _f(d)) for g, d in g1["i_6_differing"]["per_group"].items()]
    L += ["", "## K-G1 per model (descriptive, groups fixed)", "", "| model | estimate [95%] |", "|---|---|"]
    L += ["| %s | %s |" % (m, _ci(c)) for m, c in g1["per_model"].items()]
    L += ["", "## K-G1 by task kind (descriptive)", "", "| kind | (ii) 16 groups | (i) 6 groups |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (k, _ci(v["ii_16_groups"]), _ci(v["i_6_differing"]))
          for k, v in res["K-G1_by_kind"].items()]
    L += ["", "## K-G3 per model (objective's one-edit + ActReg pick minus base; unsafe below -0.05)", "",
          "| model | pick | arm pass | base pass | diff [95%] | safe | weak base |", "|---|---|---|---|---|---|---|"]
    for m, v in g3["per_model"].items():
        L.append("| %s | - | - | - | incomplete | - | - |" % m if v is None else
                 "| %s | %s | %.3f | %.3f | %s | %s | %s |" % (m, v["stem"].split("__", 2)[2], v["arm_pass"],
                                                             v["base_pass"], _ci(v), v["safe"], v["weak_base"]))
    L += ["", "## Base models", "", "| model | pass | parses | hit max |", "|---|---|---|---|"]
    L += ["| %s | %.3f | %.3f | %.3f |" % (k, v["test_pass"], v["parses"], v["hit_max_new"])
          for k, v in res["base"].items()]
    L += ["", "## Arms (neutral pass; share code-truncated; share at the budget)", "",
          "| model/stem | pass | truncated | hit max |", "|---|---|---|---|"]
    L += ["| %s | %.3f | %.3f | %.3f |" % (k, v, res["code_truncated_per_arm"].get(k, float("nan")),
                                         res["hit_max_per_arm"].get(k, float("nan")))
          for k, v in sorted(res["arm_pass"].items())]
    L += ["", "Excluded tasks (prompt over the limit): %s" % (json.dumps(res["excluded"]) if res["excluded"]
                                                              else "none"),
          "", "## Descriptive", "", "```", json.dumps(res["descriptive"], indent=1), "```"]
    return "\n".join(L) + "\n"


# =========================================================================== v3 counterparts, simulation
def _cell(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: float(r["test_pass"]) for r in json.load(f)["recs"]}


def v3_arms(stems: set) -> tuple[dict, list]:
    """(model, stem) -> (3 seeds x 36 v3 T tasks) neutral pass from runs_s1b (seeds 400-402)."""
    arms, ids = {}, None
    for m, s in sorted(stems):
        rows = []
        for seed in V3_SEEDS:
            c = _cell(os.path.join(V3_S1B, m, "cells", "cfT__%s__s%d__neutral.json" % (s, seed)))
            if ids is None:
                ids = sorted(c)
            if sorted(c) != ids:
                raise SystemExit("REFUSING: v3 cell %s / %s s%d has other tasks" % (m, s, seed))
            rows.append([c[t] for t in ids])
        arms[(m, s)] = np.array(rows)
    return arms, ids


def v3_counterparts(rule_json: str = RULE_JSON) -> dict:
    """The extension's estimands computed the same way on v3 T from the same stored adapters."""
    groups = groups_all(rule_json)
    stems = {(g["model"], g["picks"][r]) for g in groups for r in (LS, PR) if g["picks"][LS] != g["picks"][PR]}
    stems |= set(g3_picks(rule_json).items())
    arms, ids = v3_arms(stems)
    with open(rule_json, encoding="utf-8") as f:
        og = json.load(f)["confirm_oos"]["outcomes"]["groups"]
    g3 = {}
    for m, s in g3_picks(rule_json).items():
        b, a = og["%s / %s" % (m, G3_APPROACH)]["base_T_pass"], ST.point(arms[(m, s)])
        g3[m] = {"stem": s, "arm_pass": a, "base_pass": b, "diff": a - b, "safe": a - b >= -REP.MARGIN}
    return {"source": "runs_s1b cells, seeds 400-402, v3 T tasks, neutral pass; base from rule_compare.json",
            "n_tasks": len(ids), "K-G1": k_g1_full(groups, arms), "K-G3": g3}


def simulate(n_sim: int = N_SIM, n_tasks: int = 41, seed: int = SIM_SEED) -> dict:
    """K-G1 verdict shares if ClassEval behaved like v3 T: each replicate draws n_tasks of the v3
    tasks with replacement (one draw for every arm); 'zero effect' swaps the two picks of each
    differing group at random per (seed, task)."""
    rng = np.random.default_rng(seed)
    groups = groups_all()
    diff = [g for g in groups if g["picks"][LS] != g["picks"][PR]]
    arms, ids = v3_arms({(g["model"], g["picks"][r]) for g in diff for r in (LS, PR)})
    keys = ("K-G1 (ii)", "K-G1 (i)", "K-G1-NI (i)", "K-G1-NI (ii)")
    out = {k: {"v3 effect": {}, "zero effect": {}} for k in keys}
    f = len(groups) / len(diff)
    pairs = [(g["name"], (g["model"], g["picks"][LS]), (g["model"], g["picks"][PR])) for g in groups]
    for _ in range(n_sim):
        idx = rng.integers(0, len(ids), n_tasks)
        for scen in ("v3 effect", "zero effect"):
            ka = {k: v[:, idx] for k, v in arms.items()}
            if scen == "zero effect":
                for _, a, b in pairs:
                    if a != b:
                        msk = rng.random(ka[a].shape) < 0.5
                        ka[a], ka[b] = np.where(msk, ka[b], ka[a]), np.where(msk, ka[a], ka[b])
            r = ST.k_paired(pairs, ka, seed=int(rng.integers(1 << 30)))
            vs = (ST.v_superior(r["lo"], r["hi"]), ST.v_superior(r["lo"] * f, r["hi"] * f),
                  ST.v_noninferior(r["estimate"] * f, r["lo"] * f, REP.MARGIN),
                  ST.v_noninferior(r["estimate"], r["lo"], REP.MARGIN))
            for k, v in zip(keys, vs):
                out[k][scen][v] = out[k][scen].get(v, 0) + 1
    res = {"n_sim": n_sim, "n_tasks": n_tasks, "seed": seed, "n_v3_tasks": len(ids),
           "share": {p: {s: {v: c / n_sim for v, c in d.items()} for s, d in sc.items()} for p, sc in out.items()}}
    res["conditional_on_qwen3b"] = simulate_conditional(n_sim, seed + 1)
    return res


def simulate_conditional(n_sim: int = N_SIM, seed: int = SIM_SEED + 1) -> dict | None:
    """As `simulate`, but Qwen-3B's three differing groups are held at their ClassEval records
    from the frozen trimmed run (already observed; 41 tasks in order) and only the StarCoder2 and
    Qwen-7B groups are drawn from v3 (as observed, or with the arms swapped: zero effect). An
    approximation: task j of ClassEval is paired with the j-th drawn v3 task in the bootstrap."""
    recs = k_records(REP.load_records(RUN_NAME))
    if not recs:
        return None
    ids = sorted({x["id"] for r in recs.values() for x in r["recs"]})
    pn, _ = REP.k_arms(REP.Table(recs, ids), "neutral", "test_pass")
    rng = np.random.default_rng(seed)
    groups = groups_all()
    diff = [g for g in groups if g["picks"][LS] != g["picks"][PR]]
    new = [g for g in diff if g["model"] != "qwen3b"]
    v3, v3_ids = v3_arms({(g["model"], g["picks"][r]) for g in new for r in (LS, PR)})
    pairs = [(g["name"], (g["model"], g["picks"][LS]), (g["model"], g["picks"][PR])) for g in groups]
    out: dict = {"v3 effect": {}, "zero effect": {}}
    for _ in range(n_sim):
        idx = rng.integers(0, len(v3_ids), len(ids))
        for scen in out:
            ka = {k: v for k, v in pn.items() if k[0] == "qwen3b"}
            ka.update({k: v[:, idx] for k, v in v3.items()})
            if scen == "zero effect":
                for g in new:
                    a, b = (g["model"], g["picks"][LS]), (g["model"], g["picks"][PR])
                    msk = rng.random(ka[a].shape) < 0.5
                    ka[a], ka[b] = np.where(msk, ka[b], ka[a]), np.where(msk, ka[a], ka[b])
            r = ST.k_paired(pairs, ka, seed=int(rng.integers(1 << 30)))
            v = ST.v_superior(r["lo"], r["hi"])
            out[scen][v] = out[scen].get(v, 0) + 1
    return {"n_sim": n_sim, "seed": seed, "K-G1 (ii)": {s: {v: c / n_sim for v, c in d.items()}
                                                         for s, d in out.items()}}


# =========================================================================== main
def _write(name: str, res: dict, header: str = "") -> None:
    out = check_write(os.path.join(OUT_ROOT, "heldout"))
    for ext in ("json", "md"):
        if os.path.exists(os.path.join(out, "%s.%s" % (name, ext))):
            raise SystemExit("REFUSING: %s.%s exists; reports are never overwritten" % (name, ext))
    with open(os.path.join(out, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, name + ".md"), "w", encoding="utf-8") as f:
        f.write(header + markdown(res))


def _dump(path: str, res: dict) -> None:
    with open(check_write(path), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--v3", action="store_true")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--altx", action="store_true", help="with --report: corrected-extractor sensitivity")
    ap.add_argument("--truncate", type=int, help="with --report: budget sensitivity at N tokens")
    a = ap.parse_args(argv)
    if a.plan:
        from .gap_classeval_plan import plan
        us = kfull(plan())
        print("\n".join("%d %s %s" % (u.phase, u.paper, u.key) for u in us))
        print("%d cells" % len(us))
    if a.v3:
        _dump(os.path.join(OUT_ROOT, "v3_counterparts_full.json"), v3_counterparts())
    if a.simulate:
        _dump(os.path.join(OUT_ROOT, "simulation_full.json"), simulate(a.n_sim))
    if a.report:
        records = k_records(REP.load_records(RUN_NAME))
        name, header, changed = "report_full", "", None
        if a.altx:
            from .gap_classeval_altx import rescore_records
            records, changed = rescore_records(records)
            name, header = "report_full_altx", "Sensitivity: corrected extractor (gap_extract_audit.alt_extract).\n\n"
        elif a.truncate:
            from .gap_classeval_sens import truncate_records
            records = truncate_records(records, a.truncate)
            name = "report_full_trunc%d" % a.truncate
            header = "Sensitivity: every generation cut at %d generated tokens and re-scored.\n\n" % a.truncate
        res = analyse_full(records)
        if header:
            res["sensitivity"] = header.strip()
        if changed is not None:
            res["rescored"] = changed
        _write(name, res, header)
        print(header + markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
