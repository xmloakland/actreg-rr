"""G1 report: analysis of the ClassEval confirmatory cells under runs_gap/classeval/DESIGN.md (CPU).

    cd <root>/actreg_rr/harness
    python -X utf8 -m actreg2.gap_classeval_report --split heldout     # or --split smoke (dry run)

Reads the records on REC_ROOT (model text stays there) and writes only aggregates:
runs_gap/classeval/<heldout|dryrun_smoke>/report.json and report.md. Predictions K-G1..K-G4 and
C-G1..C-G3 are reported held / not held / not resolved by the rules frozen in DESIGN.md; a
prediction whose cells are not all present is reported "incomplete", never decided.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import gap_classeval_stats as ST
from .gap_classeval_plan import (ACTREG3_SRC, C_SEEDS, MODELS, OUT_ROOT, REC_ROOT, RULE_JSON, SCOPE_C_MODELS,
                                 SCOPE_K_MODELS,
                                 check_write, k_settings)

OUT_OF_SCOPE = "out of scope (trimmed design, DESIGN.md)"
K_G3_MODELS = SCOPE_K_MODELS

MARGIN = 0.05            # safety margin (Paper K) and the K-G1 / K-G4 margins
COLLAPSE = 0.30          # Paper C's collapse threshold
FLOOR = 0.10             # directive floor (DESIGN.md "Floor")
WEAK_BASE = 0.30         # base neutral pass below this: safety / collapse flags weakly informative
OUTCOMES = {"pass_n": ("neutral", "test_pass"), "pass_d": ("directive", "test_pass"),
            "joint_d": ("directive", "joint")}


# =========================================================================== records
def load_records(split: str, root: str = REC_ROOT) -> dict:
    """key -> {"meta", "recs"} for every record of the split."""
    out = {}
    base = os.path.join(root, split)
    for m in MODELS:
        d = os.path.join(base, m)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    r = json.load(fh)
                out[r["meta"]["key"]] = r
    return out


def entry_ne(rec: dict) -> bool:
    """Paper C's entry-class NameError: a failed record whose error is a NameError naming the
    task's public class (actreg3.failures classify and missing_name, imported)."""
    sys.path.insert(0, ACTREG3_SRC) if ACTREG3_SRC not in sys.path else None
    from actreg3 import failures as F
    return (F.classify(rec.get("test_err"), rec["parses"], rec.get("gen")) == "name_error"
            and F.missing_name(rec.get("test_err")) == rec["entry"])


class Table:
    """Outcome lookup: (model, arm, prompt, field) -> {task id: value}; task order per model."""

    def __init__(self, records: dict, task_ids: list):
        self.task_ids, self.cells, self.kind = task_ids, {}, {}
        for r in records.values():
            m = r["meta"]
            self.cells[(m["model"], m["arm"], m["prompt"])] = {x["id"]: x for x in r["recs"]}
            self.kind.update({x["id"]: x["kind"] for x in r["recs"]})

    def ids_of(self, kind: str) -> list:
        return [t for t in self.task_ids if self.kind.get(t) == kind]

    def has(self, model: str, arm: str, prompt: str) -> bool:
        return (model, arm, prompt) in self.cells

    def row(self, model: str, arm: str, prompt: str, fld: str, ids: list | None = None) -> np.ndarray:
        c = self.cells[(model, arm, prompt)]
        ids = ids or self.task_ids
        return np.array([float(c[t].get(fld, np.nan)) if t in c else np.nan for t in ids])

    def arm(self, model: str, arms: list, prompt: str, fld: str, ids: list | None = None) -> np.ndarray:
        return np.stack([self.row(model, a, prompt, fld, ids) for a in arms])


# =========================================================================== base
def base_summary(tb: Table) -> dict:
    out = {}
    for m in MODELS:
        for p in ("neutral", "directive"):
            if tb.has(m, "base", p):
                out["%s/%s" % (m, p)] = {f: ST.point(tb.arm(m, ["base"], p, f))
                                         for f in ("test_pass", "joint", "parses", "hit_max_new")}
    return out


def floor_state(tb: Table, base: dict, k_arms: list) -> dict:
    """Directive floor (DESIGN.md): base directive pass < FLOOR on >= 3 of 4 models, or the
    pooled directive pass over every scored Paper-K tier-A cell < FLOOR."""
    low = [m for m in MODELS if "%s/directive" % m in base and base["%s/directive" % m]["test_pass"] < FLOOR]
    vals = [ST.point(tb.arm(m, [a], "directive", "test_pass")) for m, a in k_arms if tb.has(m, a, "directive")]
    pooled = float(np.mean(vals)) if vals else None
    return {"models_below": low, "pooled_k_directive_pass": pooled,
            "floor": len(low) >= 3 or (pooled is not None and pooled < FLOOR)}


# =========================================================================== Paper K
def k_groups(rule_json: str = RULE_JSON) -> list[dict]:
    with open(rule_json, encoding="utf-8") as f:
        oos = json.load(f)["confirm_oos"]
    out = []
    for m in SCOPE_K_MODELS:
        for a, g in sorted(oos["models"][m]["groups"].items()):
            picks = {r: p["stem"] for r, p in g["rules"].items() if p and p.get("stem")}
            inh = (g.get("inherited") or {}).get("pick") or {}
            out.append({"model": m, "approach": a, "name": "%s / %s" % (m, a), "picks": picks,
                        "inherited": inh.get("stem")})
    return out


def k_arms(tb: Table, prompt: str, fld: str, ids: list | None = None) -> tuple[dict, list]:
    """stem -> (3 seeds x tasks) for every stem whose three adapters are all scored."""
    arms, missing = {}, []
    for s in k_settings():
        arms_s = [os.path.basename(p)[:-3] for p in s["adapters"]]
        if all(tb.has(s["model"], a, prompt) for a in arms_s):
            arms[(s["model"], s["stem"])] = tb.arm(s["model"], arms_s, prompt, fld, ids)
        else:
            missing.append(s["stem"])
    return arms, missing


def k_contrast(groups: list, arms: dict, ra: str, rb: str) -> dict | None:
    gs = [(g["name"], (g["model"], g["picks"][ra]), (g["model"], g["picks"][rb])) for g in groups]
    if any(a != b and (a not in arms or b not in arms) for _, a, b in gs):
        return None
    r = ST.k_paired(gs, arms)
    r["groups_only"] = ST.k_groups_only(r["per_group"])
    return r


def k_rule_table(groups: list, arms: dict, base_pass: dict, rules: list) -> dict:
    out = {}
    for r in rules:
        vals, unsafe, n = [], 0, 0
        for g in groups:
            k = (g["model"], g["picks"][r])
            if k not in arms or g["model"] not in base_pass:
                continue
            v = ST.point(arms[k])
            vals.append(v)
            unsafe += v < base_pass[g["model"]] - MARGIN
            n += 1
        out[r] = {"n_groups": n, "mean": float(np.mean(vals)) if vals else None, "unsafe": unsafe}
    return out


def k_analysis(tb: Table, base: dict, floor: dict) -> dict:
    groups = k_groups()
    pn, _ = k_arms(tb, "neutral", "test_pass")
    jd, _ = k_arms(tb, "directive", "joint")
    pd_, _ = k_arms(tb, "directive", "test_pass")
    bp = {m: base["%s/neutral" % m]["test_pass"] for m in MODELS if "%s/neutral" % m in base}
    rules = sorted({r for g in groups for r in g["picks"]})
    res = {"rules_neutral_pass": k_rule_table(groups, pn, bp, rules),
           "rules_directive_joint": k_rule_table(groups, jd, {m: 1.0 for m in bp}, rules),
           "rules_directive_pass": k_rule_table(groups, pd_, {m: 1.0 for m in bp}, rules)}
    g1 = k_contrast(groups, pn, "R-lowlr-safe", "R-proposed")
    res["K-G1"] = {"contrast": g1, "verdict": "incomplete" if g1 is None else ST.v_superior(g1["lo"], g1["hi"])}
    res["K-G1-NI"] = {"verdict": "incomplete" if g1 is None else ST.v_noninferior(g1["estimate"], g1["lo"], MARGIN),
                      "note": "secondary; held does not mean replicated"}
    res["K-G1_by_kind"] = {kd: (lambda c: None if c is None else {k_: c[k_] for k_ in ("estimate", "lo", "hi",
                                                                                     "per_group")})(
        k_contrast(groups, k_arms(tb, "neutral", "test_pass", tb.ids_of(kd))[0], "R-lowlr-safe", "R-proposed"))
        for kd in ("natural", "merged") if tb.ids_of(kd)}
    tr, _ = k_arms(tb, "neutral", "code_truncated")
    res["code_truncated_per_arm"] = {"%s/%s" % k_: float(np.nanmean(v)) for k_, v in tr.items()}
    g2 = [k_contrast(groups, pn, r, "R-lowlr-safe") for r in ("R-loss", "R-usefulness")]
    res["K-G2"] = {"contrasts": dict(zip(("R-loss", "R-usefulness"), g2)),
                   "verdict": OUT_OF_SCOPE if None in g2 else ST.v_negative(g2)}
    res["K-G3"] = k_g3(tb, groups, pn, bp)
    g4 = k_contrast(groups, jd, "R-lowlr-safe", "R-proposed")
    res["K-G4"] = {"contrast": g4, "floor": floor,
                   "verdict": OUT_OF_SCOPE if g4 is None else "not resolved (floor)" if floor["floor"]
                   else ST.v_equivalent(g4["estimate"], g4["lo"], g4["hi"], MARGIN)}
    res["directive_pass_lowlr_minus_proposed"] = k_contrast(groups, pd_, "R-lowlr-safe", "R-proposed")
    res["inherited"] = [{"group": g["name"], "stem": g["inherited"],
                         "neutral_pass": ST.point(pn[(g["model"], g["inherited"])])
                         if (g["model"], g["inherited"]) in pn else None} for g in groups if g["inherited"]]
    return res


def k_g3(tb: Table, groups: list, pn: dict, bp: dict) -> dict:
    """The joint-win objective's one-edit + ActReg pick per model against its base model."""
    rows, verdicts = {}, []
    for g in groups:
        if g["approach"] != "edit + ActReg" or g["model"] not in K_G3_MODELS:
            continue
        k, m = (g["model"], g["picks"]["R-proposed"]), g["model"]
        if k not in pn or m not in bp:
            rows[m] = None
            continue
        d = ST.arm_minus_base(pn[k], tb.arm(m, ["base"], "neutral", "test_pass"))
        rows[m] = {**d, "stem": k[1], "safe": d["estimate"] >= -MARGIN, "weak_base": bp[m] < WEAK_BASE}
        verdicts.append(rows[m]["safe"])
    verdict = "incomplete" if len(verdicts) < len(K_G3_MODELS) else "held" if all(verdicts) else "not held"
    return {"per_model": rows, "verdict": verdict}


# =========================================================================== Paper C
def c_keys(tb: Table, model: str) -> list | None:
    from actreg3.corpus_test import key_of
    from .modeling import Probe
    layer = Probe(model).layer
    ks = [(key_of(model, "orig", layer, s), key_of(model, "facade", layer, s)) for s in C_SEEDS]
    return ks if all(tb.has(model, a, "neutral") and tb.has(model, b, "neutral") for a, b in ks) else None


def c_analysis(tb: Table, base: dict) -> dict:
    sys.path.insert(0, ACTREG3_SRC) if ACTREG3_SRC not in sys.path else None
    from actreg3 import intervene_stats as IS
    keys = {m: c_keys(tb, m) for m in SCOPE_C_MODELS}
    if any(v is None for v in keys.values()):
        return {"complete": False, "models_complete": [m for m, v in keys.items() if v],
                **{p: {"verdict": "incomplete"} for p in ("C-G1", "C-G1b", "C-G2", "C-G3")}}
    pairs, per_model, d_seed, ne_seed = {}, {}, {}, {}
    for m, ks in keys.items():
        o = tb.arm(m, [a for a, _ in ks], "neutral", "test_pass")
        f = tb.arm(m, [b for _, b in ks], "neutral", "test_pass")
        pairs[m], d_seed[m] = f - o, list(np.nanmean(f, 1) - np.nanmean(o, 1))
        ne = [ne_share(tb, m, b) - ne_share(tb, m, a) for a, b in ks]
        ne_seed[m] = ne
        split_ne = {arm: ne_split(tb, m, [x[i] for x in ks]) for i, arm in enumerate(("orig", "facade"))}
        by_kind = {kd: float(np.nanmean(tb.arm(m, [b for _, b in ks], "neutral", "test_pass", tb.ids_of(kd))
                                         - tb.arm(m, [a for a, _ in ks], "neutral", "test_pass", tb.ids_of(kd))))
                   if tb.ids_of(kd) else None for kd in ("natural", "merged")}
        trunc = {arm: float(np.nanmean(tb.arm(m, [x[i] for x in ks], "neutral", "code_truncated")))
                 for i, arm in enumerate(("orig", "facade"))}
        po, pf = np.nanmean(o, 1), np.nanmean(f, 1)
        per_model[m] = {"pass_orig": float(po.mean()), "pass_facade": float(pf.mean()),
                        "collapsed_orig": int((po < COLLAPSE).sum()), "collapsed_facade": int((pf < COLLAPSE).sum()),
                        "paired": IS.paired(d_seed[m]), "entry_ne_diff": float(np.mean(ne)),
                        "collapse_defined": base["%s/neutral" % m]["test_pass"] > COLLAPSE,
                        "entry_ne_split": split_ne, "diff_by_kind": by_kind, "code_truncated": trunc}
    pooled = ST.c_pooled(pairs)
    sf = IS.pooled_test(d_seed)
    floor = all(v["pass_orig"] < FLOOR and v["pass_facade"] < FLOOR for v in per_model.values())
    g1 = "not resolved (floor)" if floor else ST.v_positive(pooled["estimate"], pooled["lo"], sf["p"])
    n_pos = sum(v["pass_facade"] > v["pass_orig"] for v in per_model.values())
    ne_t = IS.pooled_test(ne_seed)
    n_ne = sum(sum(entry_ne(x) for x in tb.cells[(m, a, "neutral")].values()) for m, ks in keys.items()
               for a, _ in ks)
    return {"complete": True, "per_model": per_model, "pooled_hier": pooled, "signflip_seed_boot": sf,
            "C-G1": {"verdict": g1, "floor": floor},
            "C-G1b": {"n_models_positive": n_pos, "verdict": OUT_OF_SCOPE if len(keys) < 4
                      else "held" if n_pos >= 3 else "not held"},
            "C-G2": {"verdict": c_g2(per_model)},
            "C-G3": {"test": ne_t, "n_entry_ne_orig": n_ne,
                     "verdict": "not resolved (too few entry NameErrors)" if n_ne < 5
                     else ST.v_below_zero(ne_t["stat"], ne_t["hi"])}}


def ne_share(tb: Table, model: str, arm: str) -> float:
    """Share of the arm's failed records that are entry-class NameErrors (0 with no failure)."""
    fails = [x for x in tb.cells[(model, arm, "neutral")].values() if not x["test_pass"]]
    return sum(entry_ne(x) for x in fails) / len(fails) if fails else 0.0


def ne_split(tb: Table, model: str, arms: list) -> dict:
    """C-G3 split (DESIGN.md M4): among the arms' failures, the share that are code-truncated, and the
    entry-class NameError share among the complete (not truncated) failures."""
    fails = [x for a in arms for x in tb.cells[(model, a, "neutral")].values() if not x["test_pass"]]
    trunc = [x for x in fails if x.get("code_truncated")]
    comp = [x for x in fails if not x.get("code_truncated")]
    return {"n_failures": len(fails), "share_truncated": len(trunc) / len(fails) if fails else None,
            "entry_ne_share_complete": sum(entry_ne(x) for x in comp) / len(comp) if comp else None,
            "entry_ne_share_truncated": sum(entry_ne(x) for x in trunc) / len(trunc) if trunc else None}


def c_g2(per_model: dict) -> str:
    defined = {m: v for m, v in per_model.items() if v["collapse_defined"]}
    hit = {m: v for m, v in defined.items() if v["collapsed_orig"] > 0}
    if not hit:
        return "not resolved (no original-order collapse where defined)"
    if any(v["collapsed_facade"] >= v["collapsed_orig"] for v in hit.values()):
        return "not held"
    return "held"


# =========================================================================== descriptive
def descriptive(records: dict) -> dict:
    """Run-on, parse and extraction-quirk counts per paper and prompt; natural / merged pass."""
    out: dict = {}
    for r in records.values():
        m = r["meta"]
        k = "%s/%s" % (m["paper"], m["prompt"])
        o = out.setdefault(k, {"n": 0, "pass": 0, "hit_max_new": 0, "parses": 0, "quirk_empty_with_class": 0,
                               "natural_pass": [0, 0], "merged_pass": [0, 0], "size_matched_pass": [0, 0]})
        for x in r["recs"]:
            o["n"] += 1
            o["pass"] += x["test_pass"]
            o["hit_max_new"] += x["hit_max_new"]
            o["parses"] += x["parses"]
            o["quirk_empty_with_class"] += (not x["gen"].strip()) and ("class " in x["text"])
            o["%s_pass" % x["kind"]][0] += x["test_pass"]
            o["%s_pass" % x["kind"]][1] += 1
            if x["size_matched"]:
                o["size_matched_pass"][0] += x["test_pass"]
                o["size_matched_pass"][1] += 1
    return out


def analyse(split: str, root: str = REC_ROOT) -> dict:
    return analyse_records(load_records(split, root), split)


def analyse_records(records: dict, split: str) -> dict:
    ids = sorted({x["id"] for r in records.values() for x in r["recs"]})
    tb = Table(records, ids)
    base = base_summary(tb)
    tier_a = [(s["model"], os.path.basename(p)[:-3]) for s in k_settings() if s["tier"] == "A"
              for p in s["adapters"]]
    floor = floor_state(tb, base, tier_a)
    return {"split": split, "n_cells": len(records), "n_tasks": len(ids), "base": base, "floor": floor,
            "K": k_analysis(tb, base, floor), "C": c_analysis(tb, base), "descriptive": descriptive(records)}


def _f(x) -> str:
    return "-" if x is None else "%+.3f" % x if isinstance(x, float) else str(x)


def markdown(res: dict) -> str:
    L = ["# G1 ClassEval confirmatory report (split %s)" % res["split"], "",
         "Cells %d, tasks %d. Design: runs_gap/classeval/DESIGN.md." % (res["n_cells"], res["n_tasks"]), "",
         "| prediction | verdict | estimate [95%] |", "|---|---|---|"]
    k, c = res["K"], res["C"]
    L.append("| K-G1-NI (secondary; held does not mean replicated) | %s | |" % k["K-G1-NI"]["verdict"])
    for p in ("K-G1", "K-G4"):
        x = k[p]["contrast"]
        L.append("| %s | %s | %s |" % (p, k[p]["verdict"], "-" if x is None else "%s [%s, %s]" % (
            _f(x["estimate"]), _f(x["lo"]), _f(x["hi"]))))
    L.append("| K-G2 | %s | %s |" % (k["K-G2"]["verdict"], "; ".join(
        "%s %s [%s, %s]" % (r, _f(v["estimate"]), _f(v["lo"]), _f(v["hi"])) for r, v in
        k["K-G2"]["contrasts"].items() if v)))
    L.append("| K-G3 | %s | %s |" % (k["K-G3"]["verdict"], "; ".join(
        "%s %s" % (m, "-" if v is None else _f(v["estimate"])) for m, v in k["K-G3"]["per_model"].items())))
    ph = c.get("pooled_hier")
    L.append("| C-G1 | %s | %s |" % (c["C-G1"]["verdict"], "-" if not ph else "%s [%s, %s], sign-flip p %.4g" % (
        _f(ph["estimate"]), _f(ph["lo"]), _f(ph["hi"]), c["signflip_seed_boot"]["p"])))
    for p in ("C-G1b", "C-G2", "C-G3"):
        L.append("| %s | %s | |" % (p, c[p]["verdict"]))
    L += ["", "Floor: %s" % json.dumps(res["floor"]), "", "## Base models", "",
          "| model/prompt | pass | joint | parses | hit max |", "|---|---|---|---|---|"]
    L += ["| %s | %.3f | %.3f | %.3f | %.3f |" % (k_, v["test_pass"], v["joint"], v["parses"], v["hit_max_new"])
          for k_, v in res["base"].items()]
    L += ["", "## Paper K, per criterion (neutral pass; unsafe = below base - 0.05)", "",
          "| rule | groups | mean | unsafe |", "|---|---|---|---|"]
    L += ["| %s | %d | %s | %d |" % (r, v["n_groups"], _f(v["mean"]), v["unsafe"])
          for r, v in k["rules_neutral_pass"].items()]
    if c.get("complete"):
        L += ["", "## Paper C, per model (neutral)", "", "| model | orig | facade | collapsed o/f | entry-NE diff |",
              "|---|---|---|---|---|"]
        L += ["| %s | %.3f | %.3f | %d/%d | %+.3f |" % (m, v["pass_orig"], v["pass_facade"], v["collapsed_orig"],
                                                      v["collapsed_facade"], v["entry_ne_diff"])
              for m, v in c["per_model"].items()]
    L += ["", "## Descriptive", "", "```", json.dumps(res["descriptive"], indent=1), "```"]
    return "\n".join(L) + "\n"


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("smoke", "heldout"), default="heldout")
    ap.add_argument("--run-name", help="records under REC_ROOT/<name> (default: the split)")
    a = ap.parse_args(argv)
    name = a.run_name or a.split
    out = check_write(os.path.join(OUT_ROOT, {"smoke": "dryrun_smoke"}.get(name, name)))
    os.makedirs(out, exist_ok=True)
    res = analyse(name)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write(markdown(res))
    print(markdown(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
