"""Out-of-sample mode of rule_compare.py: the rules applied to the confirmatory tree.

In runs_confirm/<model>/cells the selection stage stored, per candidate setting, 3 seeds
(400-402) scored on V under both prompts (cfV cells, meta.job.cell 'sel.*' / 'esc.*'; the
'lay.*' depth cells are not candidates), and the SELECTED settings then got 20 new seeds
(500-519) scored on T (cfT cells). The proposed rule was fixed before these runs
(actreg2.confirm: prospective); every other rule is applied here after the fact. A rule's
pick has a T outcome only when it is one of the settings that reached the test stage;
otherwise it is marked 'not scored on T' and listed with its selection-stage adapters as a
GPU item (S1b). Candidates follow confirm.decide: a setting needs MIN_SEEDS finite seeds
with both prompts; an edit approach with no safe one-edit setting is escalated (its one-
and three-edit settings together), for every rule.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

import rule_compare_data as D
import rule_compare_rules as R
import select_config as sc

CONFIRM_TREE = os.environ.get("ACTREG_RR_CONFIRM", r"D:/actreg_rr_locus/runs_confirm")
MIN_SEEDS = 2                 # confirm.MIN_SEEDS
SEEDS_SEL, SEEDS_TEST = [400, 401, 402], list(range(500, 520))
RE_STEM = re.compile(r"nx__(\w+?)__(F\d)@([\w.]+)__syn__(\w+)__(\w+)__lam([\d.]+)__lr([\d.]+)$")
APPR = {"edit plain": ("F1", "task"), "edit + ActReg": ("F1", "probe"),
        "LoRA plain": ("F2", "task"), "LoRA + ActReg": ("F2", "probe")}
STATEMENT = ("The proposed rule was fixed before these runs (actreg2.confirm, prospective); the "
             "other rules are applied to the same selection-stage cells after the fact. Only the "
             "settings the proposed rule selected (and the supplement settings) were scored on T, "
             "so another rule's pick has a T outcome only where it coincides with one of them.")


# ----------------------------------------------------------------------------- loading
def read_tree(model: str) -> tuple:
    """base[prompt] = (V, T); sel[stem][seed][prompt] = V recs; test[stem] = {cell, seeds}."""
    cdir = os.path.join(CONFIRM_TREE, model, "cells")
    base, sel, test, n = {}, {}, {}, {"cfA": 0, "cfV": 0, "cfV_skipped": 0, "cfT": 0}
    for name in sorted(os.listdir(cdir)):
        with open(os.path.join(cdir, name), encoding="utf-8") as fh:
            d = json.load(fh)
        job, recs = d["meta"]["job"], d["recs"]
        if name.startswith("cfA__"):
            base[job["prompt"]] = (D.compact(recs[:sc.N_VAL]), D.compact(recs[sc.N_VAL:]))
            n["cfA"] += 1
        elif name.startswith("cfV__"):
            if not job["cell"].startswith(("sel.", "esc.")):
                n["cfV_skipped"] += 1
                continue
            stem, seed = job["arm"].rsplit("__s", 1)
            sel.setdefault(stem, {}).setdefault(int(seed), {})[job["prompt"]] = D.compact(recs)
            n["cfV"] += 1
        elif name.startswith("cfT__"):
            stem, seed = job["arm"].rsplit("__s", 1)
            t = test.setdefault(stem, {"cell": job["cell"], "seeds": {}})
            t["seeds"].setdefault(int(seed), {})[job["prompt"]] = D.compact(recs)
            n["cfT"] += 1
    return base, sel, test, n


def parse_stem(model: str, stem: str) -> dict | None:
    m = RE_STEM.match(stem)
    if not m:
        return None
    _, f, loc, obj, gate, lam, lr = m.groups()
    fam = ("edit@probe" if loc == sc.PROBE[model] else "edit@" + loc) if f == "F1" else "lora@" + loc
    return {"key": [model, fam, obj, gate, float(lam), float(lr)], "fam": fam, "obj": obj,
            "family": f, "lam": float(lam), "lr": float(lr), "three": "." in loc,
            "layers": D.layers_of(model, fam)}


def same(rs: list, bs: list) -> float:
    return float(np.mean([r[3] == b[3] for r, b in zip(rs, bs)]))


def t_summary(t: dict, base_t: list) -> dict:
    rows = []
    for s, pr in sorted(t["seeds"].items()):
        if "neutral" not in pr or "directive" not in pr:
            continue
        red = [r[2] for r in pr["directive"] if r[0] and r[2] is not None]
        rows.append([np.mean([r[0] for r in pr["neutral"]]), np.mean([r[1] for r in pr["directive"]]),
                     same(pr["neutral"], base_t), sum(red), len(red),
                     sum(1 for r in pr["directive"] if r[0] and r[2] is None)])
    a = np.array(rows, float)
    red_n = a[:, 4].sum()
    return {"cell": t["cell"], "n_T": int(a.shape[0]), "T_neutral": float(a[:, 0].mean()),
            "T_directive": float(a[:, 1].mean()), "collapsed": float((a[:, 0] < D.COLLAPSE).mean()),
            "unchanged": float(a[:, 2].mean()),
            "lcom4": float(a[:, 3].sum() / red_n) if red_n else float("nan"),
            "n_passing_scored": int(red_n), "n_passing_unscored": int(a[:, 5].sum())}


def candidates(model: str, base: dict, sel: dict, test: dict) -> list:
    """Candidate summaries with V means, mean final loss and, where scored, the T outcome."""
    adir, out = os.path.join(CONFIRM_TREE, model, "adapters"), []
    for stem, seeds in sorted(sel.items()):
        p = parse_stem(model, stem)
        ok = sorted(s for s, pr in seeds.items() if "neutral" in pr and "directive" in pr)
        if p is None or len(ok) < MIN_SEEDS:
            continue
        rows = np.array([[np.mean([r[0] for r in seeds[s]["neutral"]]),
                          np.mean([r[1] for r in seeds[s]["directive"]]),
                          same(seeds[s]["neutral"], base["neutral"][0]),
                          D.loss_final(adir, "%s__s%d" % (stem, s))] for s in ok], float)
        out.append({**p, "stem": stem, "seeds": ok, "n": len(ok),
                    "V_neutral": float(rows[:, 0].mean()), "V_directive": float(rows[:, 1].mean()),
                    "V_unchanged": float(rows[:, 2].mean()), "loss": D.loss_mean(rows[:, 3]),
                    "n_loss_missing": int((~np.isfinite(rows[:, 3])).sum()),
                    "adapters": [os.path.join(adir, "%s__s%d.pt" % (stem, s)).replace("\\", "/") for s in ok],
                    "T": t_summary(test[stem], base["neutral"][1]) if stem in test else None})
    return out


# ----------------------------------------------------------------------------- analysis
def groups_of(cands: list, base_v: float) -> dict:
    """approach -> (candidate list, escalated?) with confirm.decide's escalation step."""
    out = {}
    for a, (fam, obj) in APPR.items():
        one = [c for c in cands if c["family"] == fam and c["obj"] == obj and not c["three"]]
        if not one:
            continue
        esc = fam == "F1" and not any(D.is_safe(c, base_v) for c in one)
        three = [c for c in cands if c["family"] == fam and c["obj"] == obj and c["three"]] if esc else []
        out[a] = (one + three, esc)
    return out


def pick_record(p: dict | None, proposed: dict | None) -> dict | None:
    if p is None:
        return None
    rec = {k: p.get(k) for k in ("key", "stem", "lam", "lr", "three", "layers", "n", "V_neutral",
                                 "V_directive", "V_unchanged", "loss")}
    rec["equals_proposed"] = proposed is not None and p.get("key") == proposed.get("key")
    rec["T"] = p.get("T")
    rec["scored_on_T"] = p.get("T") is not None
    rec["adapters"] = p.get("adapters") if rec["key"] is not None else None
    return rec


def analyse_model(model: str) -> dict:
    base, sel, test, counts = read_tree(model)
    bs = {"V_pass": float(np.mean([r[0] for r in base["neutral"][0]])),
          "T_pass": float(np.mean([r[0] for r in base["neutral"][1]])),
          "V_joint": float(np.mean([r[1] for r in base["directive"][0]])),
          "T_joint": float(np.mean([r[1] for r in base["directive"][1]]))}
    cands = candidates(model, base, sel, test)
    ctx = {"bV": bs["V_pass"], "bT": bs["T_pass"]}
    out = {"base": bs, "cells": counts, "n_candidates_total": len(cands),
           "scored_on_T": sorted({c["stem"]: c["T"]["cell"] for c in cands if c["T"]}.items()),
           "groups": {}}
    for a, (S, esc) in groups_of(cands, bs["V_pass"]).items():
        picks = R.apply_rules(S, ctx, R.OOS_RULES)
        prop = picks["R-proposed"]
        out["groups"][a] = {
            "escalated": esc, "n_candidates": len(S), "n_safe_V": len(R.safe_set(S, ctx)),
            "candidates": [{**{k: c[k] for k in ("key", "stem", "lam", "lr", "layers", "three", "n", "V_neutral",
                                                 "V_directive", "V_unchanged", "loss", "n_loss_missing")},
                            "scored_on_T": c["T"] is not None, "T": c["T"]} for c in S],
            "rules": {r: pick_record(picks[r], prop) for r in R.OOS_RULES}}
    out["selected_json_check"] = check_selected(model, out["groups"])
    return out


def check_selected(model: str, groups: dict) -> dict:
    p = os.path.join(CONFIRM_TREE, model, "selected.json")
    with open(p, encoding="utf-8") as fh:
        sel = json.load(fh)
    names = {"edit plain": "edit_plain", "edit + ActReg": "edit_actreg", "LoRA plain": "lora_plain",
             "LoRA + ActReg": "lora_actreg"}
    out = {"selected_json": p.replace("\\", "/"), "sha256": D.sha256(p), "groups": {}}
    for a, g in groups.items():
        s, ours = sel["picks"].get(names[a]), g["rules"]["R-proposed"]
        rec = {"stored": None if s is None else [s["lam"], s["lr"], s["edits"], s["n_settings"], s["n_safe"]],
               "ours": None if ours is None else [ours["lam"], ours["lr"], 3 if ours["three"] else 1,
                                                  g["n_candidates"], g["n_safe_V"]]}
        rec["match"] = rec["stored"] == rec["ours"]
        out["groups"][a] = rec
    return out


def analyse() -> dict:
    res = {"tree": CONFIRM_TREE, "min_seeds": MIN_SEEDS, "seeds_sel": SEEDS_SEL, "seeds_test": SEEDS_TEST,
           "rules": R.OOS_RULES, "statement": STATEMENT,
           "sha256_CONFIRM_RESULTS": D.sha256(os.path.join(CONFIRM_TREE, "CONFIRM_RESULTS.json")),
           "models": {m: analyse_model(m) for m in sc.MODELS}}
    scored, unscored, s1b = 0, 0, {}
    for m, mres in res["models"].items():
        for a, g in mres["groups"].items():
            for r, p in g["rules"].items():
                if p is None or r == "R-none":
                    continue
                if p["scored_on_T"]:
                    scored += 1
                else:
                    unscored += 1
                    s1b.setdefault((m, p["stem"]), {"model": m, "stem": p["stem"], "lam": p["lam"], "lr": p["lr"],
                                                    "layers": p["layers"], "adapters": p["adapters"],
                                                    "picked_by": []})["picked_by"].append("%s / %s" % (a, r))
    res.update({"n_picks_scored_on_T": scored, "n_picks_not_scored_on_T": unscored,
                "s1b_settings_to_score": [s1b[k] for k in sorted(s1b)], "n_s1b_settings": len(s1b),
                "all_selected_json_match": all(rec["match"] for mres in res["models"].values()
                                               for rec in mres["selected_json_check"]["groups"].values())})
    return res


# ----------------------------------------------------------------------------- markdown
def f3(x) -> str:
    return "--" if x is None or x != x else "%.3f" % x


def fe(x) -> str:
    return "--" if x is None or x != x else "%.2e" % x


def md_section(oos: dict, names: dict) -> list:
    L = ["## Out of sample: the confirmatory tree", "",
         "Tree `%s` (read-only); CONFIRM_RESULTS.json sha256 %s. Selection stage: seeds %d-%d, 30 V tasks, "
         "both prompts, a candidate needs >= %d finite seeds; test stage: seeds %d-%d, 36 T tasks. %s "
         "R-proposed's picks are checked against each model's selected.json (%s)." % (
             oos["tree"], oos["sha256_CONFIRM_RESULTS"], SEEDS_SEL[0], SEEDS_SEL[-1], MIN_SEEDS, SEEDS_TEST[0],
             SEEDS_TEST[-1], oos["statement"], "all match" if oos["all_selected_json_match"] else "MISMATCH"), ""]
    for m, mres in oos["models"].items():
        b = mres["base"]
        L += ["### %s: base V pass %s, T pass %s, T joint %s; %d candidates (cfV cells %d, depth cells skipped %d, "
              "cfT cells %d); scored on T: %s" % (names[m], f3(b["V_pass"]), f3(b["T_pass"]), f3(b["T_joint"]),
                                                  mres["n_candidates_total"], mres["cells"]["cfV"],
                                                  mres["cells"]["cfV_skipped"], mres["cells"]["cfT"],
                                                  ", ".join("%s (%s)" % (c, s) for s, c in mres["scored_on_T"])), "",
              "| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | scored on T |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, g in mres["groups"].items():
            label = "%s%s (%d cands, %d safe)" % (a, " (escalated)" if g["escalated"] else "", g["n_candidates"], g["n_safe_V"])
            for r, p in g["rules"].items():
                if p is None:
                    L.append("| %s | %s | no pick | | | | | | | | | | | | |" % (label, r))
                    continue
                t = p["T"]
                pick = "mean of %d" % g["n_candidates"] if p["key"] is None else "lr %g, lam %g, L %s" % (p["lr"], p["lam"], p["layers"])
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    label, r, pick, "yes" if p["equals_proposed"] else "no", p["n"], f3(p["V_neutral"]),
                    f3(p["V_directive"]), f3(p["V_unchanged"]), fe(p["loss"]),
                    *(["--"] * 5 if t is None else [f3(t["T_neutral"]), f3(t["collapsed"]), f3(t["T_directive"]),
                                                    f3(t["unchanged"]), f3(t["lcom4"])]),
                    ("yes (%s, %d seeds)" % (t["cell"], t["n_T"])) if t else
                    ("not scored on T (mean over candidates)" if p["key"] is None else "not scored on T")))
        L.append("")
    L += ["Picks scored on T: %d; not scored on T: %d (over %d models x approaches x %d rules, R-none excluded, "
          "whose mean would need every candidate on T). Settings to score for S1b (the 3 stored selection-stage adapters each, on T): %d." % (
              oos["n_picks_scored_on_T"], oos["n_picks_not_scored_on_T"], sum(len(x["groups"]) for x in oos["models"].values()),
              len(R.OOS_RULES) - 1, oos["n_s1b_settings"]), "",
          "| model | setting | picked by | selection-stage adapters |", "|---|---|---|---|"]
    for s in oos["s1b_settings_to_score"]:
        L.append("| %s | %s (lr %g, lam %g, L %s) | %s | %s |" % (s["model"], s["stem"], s["lr"], s["lam"], s["layers"],
                                                               "; ".join(s["picked_by"]), "; ".join(s["adapters"])))
    return L + [""]
