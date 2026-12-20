"""Out-of-sample mode of rule_compare.py: the rules applied to the confirmatory tree.

In runs_confirm/<model>/cells the selection stage stored, per candidate setting, 3 seeds
(400-402) scored on V under both prompts (cfV cells, meta.job.cell 'sel.*' / 'esc.*'; the
'lay.*' depth cells are not candidates), and the SELECTED settings then got 20 new seeds
(500-519) scored on T (cfT cells). The proposed rule was fixed before these runs
(actreg2.confirm: prospective); every other rule is applied here after the fact. A rule's
pick has a T outcome only when it is one of the settings that reached the test stage;
otherwise its T outcome comes from S1b (harness/score_s1b.py, 2026-10-26): the setting's 3
stored selection-stage adapters (seeds 400-402) scored on the same 36 T tasks under both
prompts, in S1B_TREE/<model>/cells (cfT__<stem>__s<seed>__<prompt>.json, meta.job.cell 's1b').
Both sources are aggregated the same way (t_summary: per seed the mean over the T tasks, then
the mean over seeds) and every outcome is labelled with its source and n: a confirm-tree
outcome rests on the 20 pre-specified test seeds of new training runs, an S1b outcome on the 3
selection-stage adapters whose V quantities the rule saw. A confirm outcome is preferred when
both exist. The per-rule table, regrets and bootstrap are in rule_compare_oos_table.py.
Candidates follow confirm.decide: a setting needs MIN_SEEDS finite seeds with both prompts; an
edit approach with no safe one-edit setting is escalated (its one- and three-edit settings
together), for every rule.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

import rule_compare_data as D
import rule_compare_oos_table as OT
import rule_compare_rules as R
import select_config as sc

CONFIRM_TREE = os.environ.get("ACTREG_RR_CONFIRM", r"<root>/actreg_rr_locus/runs_confirm")
S1B_TREE = os.environ.get("ACTREG_RR_S1B", r"<root>/actreg_rr/runs_s1b")
MIN_SEEDS = 2                 # confirm.MIN_SEEDS
SEEDS_SEL, SEEDS_TEST = [400, 401, 402], list(range(500, 520))
SEEDS_S1B = list(SEEDS_SEL)   # S1b scores the stored selection-stage adapters
S1B_TAGS = ("s1b", "s1c")     # cell tags in the S1b tree: alternative picks (S1b), proposed picks (S1c)
RE_STEM = re.compile(r"nx__(\w+?)__(F\d)@([\w.]+)__syn__(\w+)__(\w+)__lam([\d.]+)__lr([\d.]+)$")
APPR = {"edit plain": ("F1", "task"), "edit + ActReg": ("F1", "probe"),
        "LoRA plain": ("F2", "task"), "LoRA + ActReg": ("F2", "probe")}
STATEMENT = ("The proposed rule was fixed before these runs (actreg2.confirm, prospective); the "
             "other rules are applied to the same selection-stage cells after the fact. Only the "
             "settings the proposed rule selected (and the supplement settings) were scored on T in "
             "the confirmatory tree (20 new test seeds, 500-519); every other pick's T outcome is "
             "S1b's: the pick's 3 stored selection-stage adapters (seeds 400-402) scored on the same "
             "36 T tasks. The two sources are aggregated identically but are not the same number of "
             "runs, and the S1b adapters are the ones whose V outcome the rule read; n and source are "
             "reported with every outcome.")


# ----------------------------------------------------------------------------- loading
def read_tree(model: str) -> tuple:
    """base[prompt] = (V, T); sel[stem][seed][prompt] = V recs; test[stem] = {cell, seeds}."""
    cdir = os.path.join(CONFIRM_TREE, model, "cells")
    base, sel, test = {}, {}, {}
    n = {"cfA": 0, "cfV": 0, "cfV_skipped": 0, "cfT": 0, "s1b": 0, "s1b_settings": 0, "s1b_overlap": 0}
    t_ids = None
    for name in sorted(os.listdir(cdir)):
        with open(os.path.join(cdir, name), encoding="utf-8") as fh:
            d = json.load(fh)
        job, recs = d["meta"]["job"], d["recs"]
        if name.startswith("cfA__"):
            base[job["prompt"]] = (D.compact(recs[:sc.N_VAL]), D.compact(recs[sc.N_VAL:]))
            t_ids = [r["id"] for r in recs[sc.N_VAL:]]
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
            t = test.setdefault(stem, {"cell": job["cell"], "seeds": {}, "source": "confirm"})
            t["seeds"].setdefault(int(seed), {})[job["prompt"]] = D.compact(recs)
            n["cfT"] += 1
    s1b = read_s1b(model, n, t_ids)
    n["s1b_overlap"] = len(set(s1b) & set(test))
    return base, sel, test, s1b, n


def read_s1b(model: str, n: dict, t_ids: list | None) -> dict:
    """s1b[stem] = {cell, seeds, source 's1b'} from the S1b tree: the selection-stage adapters
    scored on T, meta.job.cell 's1b' (the alternative rules' picks) or 's1c' (the proposed
    picks, score_s1b.py --settings proposed). Kept apart from the confirmatory test stage so that
    a setting can carry both outcomes. The cells must hold the 36 T tasks in the confirmatory
    order (checked against the cfA cell)."""
    cdir, out = os.path.join(S1B_TREE, model, "cells"), {}
    if not os.path.isdir(cdir):
        return out
    for name in sorted(os.listdir(cdir)):
        if not name.startswith("cfT__") or not name.endswith(".json"):
            continue
        with open(os.path.join(cdir, name), encoding="utf-8") as fh:
            d = json.load(fh)
        job, recs = d["meta"]["job"], d["recs"]
        assert job["cell"] in S1B_TAGS and job["model"] == model, name
        assert t_ids is None or [r["id"] for r in recs] == t_ids, "task order differs: " + name
        stem, seed = job["arm"].rsplit("__s", 1)
        n["s1b"] += 1
        n["tag_" + job["cell"]] = n.get("tag_" + job["cell"], 0) + 1
        t = out.setdefault(stem, {"cell": job["cell"], "seeds": {}, "source": "s1b"})
        t["seeds"].setdefault(int(seed), {})[job["prompt"]] = D.compact(recs)
    n["s1b_settings"] = len(out)
    return out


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
    seeds = [s for s, pr in sorted(t["seeds"].items()) if "neutral" in pr and "directive" in pr]
    return {"cell": t["cell"], "source": t.get("source", "confirm"), "seeds": seeds,
            "n_T": int(a.shape[0]), "T_neutral": float(a[:, 0].mean()),
            "T_directive": float(a[:, 1].mean()), "collapsed": float((a[:, 0] < D.collapse_line(float(np.mean([r[0] for r in base_t])))).mean()),
            "unchanged": float(a[:, 2].mean()),
            "lcom4": float(a[:, 3].sum() / red_n) if red_n else float("nan"),
            "n_passing_scored": int(red_n), "n_passing_unscored": int(a[:, 5].sum())}


def candidates(model: str, base: dict, sel: dict, test: dict, s1b: dict) -> list:
    """Candidate summaries with V means, mean final loss and, where scored, the T outcome: 'T' is
    the confirmatory test stage's where it exists, else S1b's; 'T_s1b' is the selection-stage
    adapters' outcome alone (None until scored), for the same-source table."""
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
                    "T": t_summary(test[stem], base["neutral"][1]) if stem in test else
                         t_summary(s1b[stem], base["neutral"][1]) if stem in s1b else None,
                    "T_s1b": t_summary(s1b[stem], base["neutral"][1]) if stem in s1b else None})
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
    rec["T_s1b"] = p.get("T_s1b")
    rec["scored_on_T"] = p.get("T") is not None
    rec["T_source"] = None if p.get("T") is None else p["T"]["source"]
    rec["adapters"] = p.get("adapters") if rec["key"] is not None else None
    return rec


def analyse_model(model: str, inherited: dict | None = None) -> dict:
    """inherited: approach -> {'lam','lr',...} (the main study's rule, from the in-sample
    analysis) gives the R-inherited reference pick per group where that setting is a candidate."""
    base, sel, test, s1b, counts = read_tree(model)
    bs = {"V_pass": float(np.mean([r[0] for r in base["neutral"][0]])),
          "T_pass": float(np.mean([r[0] for r in base["neutral"][1]])),
          "V_joint": float(np.mean([r[1] for r in base["directive"][0]])),
          "T_joint": float(np.mean([r[1] for r in base["directive"][1]]))}
    cands = candidates(model, base, sel, test, s1b)
    ctx = {"bV": bs["V_pass"], "bT": bs["T_pass"]}
    out = {"base": bs, "cells": counts, "n_candidates_total": len(cands),
           "scored_on_T": sorted({c["stem"]: c["T"]["cell"] for c in cands
                                  if c["T"] and c["T"]["source"] == "confirm"}.items()),
           "scored_on_T_s1b": sorted(c["stem"] for c in cands if c["T"] and c["T"]["source"] == "s1b"),
           "groups": {}}
    for a, (S, esc) in groups_of(cands, bs["V_pass"]).items():
        picks = R.apply_rules(S, ctx, R.OOS_RULES)
        prop = picks["R-proposed"]
        spec = (inherited or {}).get(a)
        inh = None if spec is None else R.r_inherited(S, {**ctx, "inherited": spec})
        out["groups"][a] = {
            "inherited": {"spec": None if spec is None else {"lam": spec["lam"], "lr": spec["lr"]},
                          "in_candidates": inh is not None, "pick": pick_record(inh, prop)},
            "escalated": esc, "n_candidates": len(S), "n_safe_V": len(R.safe_set(S, ctx)),
            "candidates": [{**{k: c[k] for k in ("key", "stem", "lam", "lr", "layers", "three", "n", "V_neutral",
                                                 "V_directive", "V_unchanged", "loss", "n_loss_missing")},
                            "scored_on_T": c["T"] is not None, "T": c["T"], "T_s1b": c["T_s1b"]} for c in S],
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


def analyse(inherited: dict | None = None) -> dict:
    """inherited: model -> approach -> inherited spec (rule_compare.analyse_model's 'inherited')."""
    res = {"tree": CONFIRM_TREE, "s1b_tree": S1B_TREE, "min_seeds": MIN_SEEDS, "seeds_sel": SEEDS_SEL,
           "seeds_test": SEEDS_TEST, "seeds_s1b": SEEDS_S1B, "rules": R.OOS_RULES, "statement": STATEMENT,
           "sha256_CONFIRM_RESULTS": D.sha256(os.path.join(CONFIRM_TREE, "CONFIRM_RESULTS.json")),
           "sha256_s1b_ledger": D.sha256(os.path.join(S1B_TREE, "ledger.jsonl")),
           "models": {m: analyse_model(m, (inherited or {}).get(m)) for m in sc.MODELS}}
    by_source, unscored, s1b = {"confirm": 0, "s1b": 0}, 0, {}
    for m, mres in res["models"].items():
        for a, g in mres["groups"].items():
            for r, p in g["rules"].items():
                if p is None or r == "R-none":
                    continue
                if p["T_source"] == "confirm":
                    by_source["confirm"] += 1
                    continue
                by_source["s1b"] += p["scored_on_T"]
                unscored += not p["scored_on_T"]
                rec = s1b.setdefault((m, p["stem"]), {"model": m, "stem": p["stem"], "lam": p["lam"], "lr": p["lr"],
                                                      "layers": p["layers"], "adapters": p["adapters"],
                                                      "picked_by": [], "s1b_scored": p["scored_on_T"],
                                                      "n_T": None if p["T"] is None else p["T"]["n_T"]})
                rec["picked_by"].append("%s / %s" % (a, r))
    res.update({"n_picks_scored_on_T": sum(by_source.values()), "n_picks_scored_by_source": by_source,
                "n_picks_not_scored_on_T": unscored,
                "s1b_settings_to_score": [s1b[k] for k in sorted(s1b)], "n_s1b_settings": len(s1b),
                "n_s1b_settings_scored": sum(v["s1b_scored"] for v in s1b.values()),
                "s1b_cells": {m: mres["cells"].get("tag_s1b", 0) for m, mres in res["models"].items()},
                "s1c_cells": {m: mres["cells"].get("tag_s1c", 0) for m, mres in res["models"].items()},
                "all_selected_json_match": all(rec["match"] for mres in res["models"].values()
                                               for rec in mres["selected_json_check"]["groups"].values())})
    res["outcomes"] = OT.analyse(res)
    return res


# ----------------------------------------------------------------------------- markdown
def f3(x) -> str:
    return "--" if x is None or x != x else "%.3f" % x


def fe(x) -> str:
    return "--" if x is None or x != x else "%.2e" % x


def md_section(oos: dict, names: dict) -> list:
    L = ["## Out of sample: the confirmatory tree", "",
         "Tree `%s` (read-only); CONFIRM_RESULTS.json sha256 %s. Selection stage: seeds %d-%d, 30 V tasks, "
         "both prompts, a candidate needs >= %d finite seeds; test stage: seeds %d-%d, 36 T tasks. S1b tree "
         "`%s` (read-only; ledger sha256 %s): cells %s, %d settings scored of the %d the alternative rules "
         "name, seeds %d-%d (the stored selection-stage adapters), the same 36 T tasks in the same order. %s "
         "R-proposed's picks are checked against each model's selected.json (%s)." % (
             oos["tree"], oos["sha256_CONFIRM_RESULTS"], SEEDS_SEL[0], SEEDS_SEL[-1], MIN_SEEDS, SEEDS_TEST[0],
             SEEDS_TEST[-1], oos["s1b_tree"], oos["sha256_s1b_ledger"] or "absent",
             ", ".join("%s %d" % kv for kv in oos["s1b_cells"].items()), oos["n_s1b_settings_scored"],
             oos["n_s1b_settings"], SEEDS_S1B[0], SEEDS_S1B[-1], oos["statement"],
             "all match" if oos["all_selected_json_match"] else "MISMATCH"), ""]
    for m, mres in oos["models"].items():
        b = mres["base"]
        L += ["### %s: base V pass %s, T pass %s, T joint %s; %d candidates (cfV cells %d, depth cells skipped %d, "
              "cfT cells %d); scored on T in the confirmatory tree: %s; scored on T by S1b (%d cells): %d settings" % (
                  names[m], f3(b["V_pass"]), f3(b["T_pass"]), f3(b["T_joint"]), mres["n_candidates_total"],
                  mres["cells"]["cfV"], mres["cells"]["cfV_skipped"], mres["cells"]["cfT"],
                  ", ".join("%s (%s)" % (c, s) for s, c in mres["scored_on_T"]), mres["cells"]["s1b"],
                  len(mres["scored_on_T_s1b"])), "",
              "| approach | rule | pick | = proposed | n | V pass | V joint | V unchanged | loss | T pass | collapsed | T joint | unchanged | LCOM4 | T outcome: source (cell, seeds) |",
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
                    source_txt(t) if t else
                    ("not scored on T (mean over candidates)" if p["key"] is None else "not scored on T")))
        L.append("")
    L += ["Picks scored on T: %d (%d from the confirmatory test stage, %d from S1b); not scored on T: %d (over %d "
          "models x approaches x %d rules, R-none excluded, whose mean would need every candidate on T). The %d "
          "settings the alternative rules name and the confirmatory test stage did not score were scored by S1b "
          "on 2026-10-26 (harness/score_s1b.py; the 3 stored selection-stage adapters each, on T): %d of %d have "
          "their outcome below." % (
              oos["n_picks_scored_on_T"], oos["n_picks_scored_by_source"]["confirm"], oos["n_picks_scored_by_source"]["s1b"],
              oos["n_picks_not_scored_on_T"], sum(len(x["groups"]) for x in oos["models"].values()),
              len(R.OOS_RULES) - 1, oos["n_s1b_settings"], oos["n_s1b_settings_scored"], oos["n_s1b_settings"]), "",
          "| model | setting | picked by | S1b outcome | selection-stage adapters |", "|---|---|---|---|---|"]
    for s in oos["s1b_settings_to_score"]:
        L.append("| %s | %s (lr %g, lam %g, L %s) | %s | %s | %s |" % (
            s["model"], s["stem"], s["lr"], s["lam"], s["layers"], "; ".join(s["picked_by"]),
            "scored (%d seeds)" % s["n_T"] if s["s1b_scored"] else "MISSING", "; ".join(s["adapters"])))
    return L + [""] + OT.md_section(oos["outcomes"], names)


def source_txt(t: dict) -> str:
    seeds = "%d-%d" % (t["seeds"][0], t["seeds"][-1]) if t["seeds"] else "none"
    if t["source"] == "confirm":
        return "confirm test stage (%s, %d seeds %s)" % (t["cell"], t["n_T"], seeds)
    return "S1b (%d selection-stage seeds %s)" % (t["n_T"], seeds)
