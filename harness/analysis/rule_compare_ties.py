"""Tie analysis of the proposed rule (concern K6) for rule_compare.py.

Per group the proposed rule maximizes one objective over one pool: V directive joint-win
over the safe set, or, when nothing is safe, V neutral pass over all candidates. The
top-two margin is the best value minus the second best in that pool (None when the pool
has one candidate). The tie rule keeps every pool member within TIE of the best and takes
the lowest learning rate among them (ties: highest objective, then the usual tie-break).
Reported in-sample (stored grid) and on the confirmatory tree's selection stage, where a
changed pick has a T outcome only if that setting was scored on T.
"""
from __future__ import annotations

import rule_compare_data as D
import rule_compare_rules as R

TIE = 0.03


def pool_of(S: list, ctx: dict) -> tuple:
    safe = R.safe_set(S, ctx)
    return (safe, "V_directive") if safe else (S, "V_neutral")


def margin(S: list, ctx: dict) -> dict:
    pool, obj = pool_of(S, ctx)
    vals = sorted((s[obj] for s in pool), reverse=True)
    return {"objective": obj, "pool": len(pool),
            "margin": None if len(vals) < 2 else float(vals[0] - vals[1])}


def r_tie(S: list, ctx: dict, tie: float = TIE) -> dict:
    pool, obj = pool_of(S, ctx)
    best = max(s[obj] for s in pool)
    near = [s for s in pool if s[obj] >= best - tie - D.TOL]
    lo = min(s["lr"] for s in near)
    return R.pick_max([s for s in near if s["lr"] == lo], obj)


def _key(s: dict | None):
    return None if s is None else tuple(s["key"])


def _setting(s: dict) -> dict:
    return {"lr": s["lr"], "lam": s["lam"], "layers": s["layers"]}


def _t_of(s: dict) -> dict | None:
    t = s.get("T") if "T" in s else s
    if t is None:
        return None
    return {"T_neutral": t["T_neutral"], "T_directive": t["T_directive"]}


def group_record(S: list, ctx: dict) -> dict:
    """Margin, proposed pick, tie-rule pick, whether it changed and both T outcomes."""
    prop, tie = R.r_proposed(S, ctx), r_tie(S, ctx)
    pool, obj = pool_of(S, ctx)
    best = max(s[obj] for s in pool)
    rec = {**margin(S, ctx), "n_within_tie": sum(1 for s in pool if s[obj] >= best - TIE - D.TOL),
           "proposed": _setting(prop), "tie_pick": _setting(tie), "changed": _key(prop) != _key(tie),
           "proposed_T": _t_of(prop), "tie_pick_T": _t_of(tie)}
    if rec["changed"] and rec["proposed_T"] and rec["tie_pick_T"]:
        rec["delta_T_neutral"] = rec["tie_pick_T"]["T_neutral"] - rec["proposed_T"]["T_neutral"]
        rec["delta_T_directive"] = rec["tie_pick_T"]["T_directive"] - rec["proposed_T"]["T_directive"]
    return rec


def analyse_insample(models: dict) -> dict:
    out = {}
    for m, mres in models.items():
        ctx = {"bV": mres["base"]["V_pass"], "bT": mres["base"]["T_pass"]}
        for name, g in mres["groups"].items():
            if g["n_candidates"] > 1:
                out["%s / %s" % (m, name)] = {"kind": g["kind"], **group_record(g["candidates"], ctx)}
    return out


def analyse_oos(oos: dict) -> dict:
    out = {}
    for m, mres in oos["models"].items():
        ctx = {"bV": mres["base"]["V_pass"], "bT": mres["base"]["T_pass"]}
        for a, g in mres["groups"].items():
            out["%s / %s" % (m, a)] = {"kind": "escalated" if g["escalated"] else "group",
                                       **group_record(g["candidates"], ctx)}
    return out


def summary(recs: dict) -> dict:
    ms = [r["margin"] for r in recs.values() if r["margin"] is not None]
    return {"n_groups": len(recs), "n_with_margin": len(ms),
            "n_margin_below_tie": sum(1 for x in ms if x <= TIE + D.TOL),
            "n_changed": sum(r["changed"] for r in recs.values()),
            "n_changed_with_T": sum(1 for r in recs.values() if r["changed"] and r["tie_pick_T"]),
            "min_margin": min(ms) if ms else None, "median_margin": sorted(ms)[len(ms) // 2] if ms else None}


def analyse(res: dict) -> dict:
    ins, oos = analyse_insample(res["models"]), analyse_oos(res["confirm_oos"])
    return {"tie": TIE, "insample": ins, "insample_summary": summary(ins),
            "oos": oos, "oos_summary": summary(oos)}


# ----------------------------------------------------------------------------- output
def f3(x) -> str:
    return "--" if x is None else "%.3f" % x


def st(x: dict) -> str:
    return "lr %g, lam %g, L %s" % (x["lr"], x["lam"], x["layers"])


def md_rows(recs: dict) -> list:
    L = ["| group | kind | objective | pool | within %.2f | top-two margin | proposed | tie rule | changed | proposed T pass / joint | tie pick T pass / joint |" % TIE,
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in recs.items():
        pt, tt = r["proposed_T"], r["tie_pick_T"]
        L.append("| %s | %s | %s | %d | %d | %s | %s | %s | %s | %s | %s |" % (
            name, r["kind"], r["objective"], r["pool"], r["n_within_tie"], f3(r["margin"]), st(r["proposed"]),
            st(r["tie_pick"]), "yes" if r["changed"] else "no",
            "--" if pt is None else "%s / %s" % (f3(pt["T_neutral"]), f3(pt["T_directive"])),
            "--" if tt is None else "%s / %s" % (f3(tt["T_neutral"]), f3(tt["T_directive"]))))
    return L


def md_section(t: dict) -> list:
    L = ["## Ties (K6): top-two margin of the proposed rule's objective and a tie rule", "",
         "Objective: V directive joint-win over the safe set, or V neutral pass over all candidates when "
         "nothing is safe. Margin: best minus second best in that pool. Tie rule: among pool members within "
         "%.2f of the best, the lowest learning rate (then the highest objective, then the usual tie-break). "
         "A changed pick's T outcome is the stored cell's (in-sample) or the confirmatory test stage's where "
         "that setting was scored." % TIE, ""]
    for part, key in (("In-sample (stored grid, groups with more than one candidate)", "insample"),
                      ("Out of sample (confirmatory selection stage, 16 groups)", "oos")):
        s = t[key + "_summary"]
        L += ["### %s: %d groups, %d with a margin, %d within %.2f, %d picks changed (%d with a T outcome); "
              "min margin %s, median %s" % (part, s["n_groups"], s["n_with_margin"], s["n_margin_below_tie"], TIE,
                                           s["n_changed"], s["n_changed_with_T"], f3(s["min_margin"]),
                                           f3(s["median_margin"])), ""] + md_rows(t[key]) + [""]
    return L


def write_tex(t: dict, path: str, comment: str, names: dict, appr: dict) -> None:
    L = [comment + "%% Columns: model & group & objective & pool & margin & proposed (lr, lambda) & tie-rule "
         "pick & T pass proposed / tie pick & T joint-win proposed / tie pick. In-sample rows, then the "
         "confirmatory selection stage; '--' = not scored on T."]
    for key in ("insample", "oos"):
        for name, r in t[key].items():
            m, g = name.split(" / ", 1)
            label = appr.get(g.replace(" (escalated)", ""), g) + (" (esc.)" if "escalated" in g else "")
            pt, tt = r["proposed_T"], r["tie_pick_T"]
            L.append("%s & %s & %s & %d & %s & %s & %s & %s & %s \\\\" % (
                names[m], label, "joint-win" if r["objective"] == "V_directive" else "pass", r["pool"],
                f3(r["margin"]) if r["margin"] is not None else "--", _tex_setting(r["proposed"]),
                _tex_setting(r["tie_pick"]) if r["changed"] else "same",
                _pair(pt, tt, "T_neutral"), _pair(pt, tt, "T_directive")))
        L.append(r"\midrule" if key == "insample" else r"\bottomrule")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def _pair(pt, tt, k) -> str:
    return "%s / %s" % ("--" if pt is None else "%.2f" % pt[k], "--" if tt is None else "%.2f" % tt[k])


def _tex_setting(x: dict) -> str:
    return "%s, %s" % (x["lr"], "--" if x["lam"] == 0 else "%g" % x["lam"])
