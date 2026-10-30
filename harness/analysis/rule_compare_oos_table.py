"""Per-rule out-of-sample outcome table for rule_compare.py (the confirmatory selection stage).

Input: rule_compare_oos.analyse()'s per-model groups, where every candidate that reached a
test stage carries a T summary labelled by source: 'confirm' (the 20 pre-specified test seeds
500-519 of new training runs, the replication's own outcome) or 's1b' (the 3 stored
selection-stage adapters, seeds 400-402, scored on the same 36 T tasks by harness/score_s1b.py).
Per group and rule: the pick's T pass and T joint-win, its regret on each axis against the best
candidate WITH an outcome in the group (the T oracle over the full candidate set does not exist
on this tree: candidates no rule picked were never scored), and whether the pick is unsafe on T
(T pass < base T pass - delta). Pooled over the 16 groups and per model, with percentile
bootstrap intervals over groups (SEED, B_OOS resamples; the same group draw serves every rule
that covers all groups, so the paired differences against the proposed rule use it too).
R-inherited is a reference row with its own coverage (its setting is a candidate only where the
grid holds it and has an outcome only where some rule's pick named it); R-none has no outcome
(its mean would need every candidate on T).
"""
from __future__ import annotations

import numpy as np

import rule_compare_data as D
import rule_compare_rules as R

RULES = [r for r in R.OOS_RULES if r != "R-none"]      # the seven rules with a pick in every group
ROWS = RULES + ["R-inherited"]
B_OOS, SEED = 2000, 0
AGG = ("T_neutral", "T_directive", "regret_pass", "regret_joint")
CONSTRAINED = ["R-proposed", "R-rewrite", "R-lowlr-safe"]
UNCONSTRAINED = ["R-safety", "R-usefulness", "R-lowlr", "R-loss"]
PICK = ("key", "lr", "lam", "layers", "equals_proposed")


# ----------------------------------------------------------------------------- per group
def group_outcomes(g: dict, bV: float, bT: float, tkey: str = "T") -> dict:
    """Outcomes of every rule's pick in one group, regrets against the best scored candidate.
    tkey 'T': the mixed-source outcome (confirm where it exists, else S1b); 'T_s1b': the
    selection-stage adapters' outcome for every pick (same source; None until scored)."""
    scored = [c for c in g["candidates"] if c[tkey]]
    best_pass = max((c[tkey]["T_neutral"] for c in scored), default=None)
    tsafe = [c for c in scored if c[tkey]["T_neutral"] >= bT - D.DELTA - D.TOL]
    best_joint = max((c[tkey]["T_directive"] for c in (tsafe or scored)), default=None)
    picks = {**g["rules"], "R-inherited": g["inherited"]["pick"]}
    rules = {}
    for r in ROWS:
        p = picks.get(r)
        if p is None or p[tkey] is None:
            rules[r] = None
            continue
        t = p[tkey]
        rules[r] = {**{k: p[k] for k in PICK}, "source": t["source"], "n_T": t["n_T"], "seeds": t["seeds"],
                    "T_neutral": t["T_neutral"], "T_directive": t["T_directive"], "collapsed": t["collapsed"],
                    "unchanged": t["unchanged"], "regret_pass": best_pass - t["T_neutral"],
                    "regret_joint": best_joint - t["T_directive"],
                    "unsafe_T": bool(t["T_neutral"] < bT - D.DELTA - D.TOL),
                    "safe_V": bool(p["V_neutral"] >= bV - D.DELTA - D.TOL)}
    return {"n_candidates": g["n_candidates"], "n_safe_V": g["n_safe_V"], "escalated": g["escalated"],
            "n_scored": len(scored), "n_T_safe_scored": len(tsafe), "base_T_pass": bT, "outcome_key": tkey,
            "oracle_pass_scored": best_pass, "oracle_joint_scored": best_joint,
            "oracle_joint_flagged": not tsafe, "rules": rules}


def _best(o: dict, metric: str, r: str) -> bool:
    vals = {k: o["rules"][k][metric] for k in RULES if o["rules"][k]}
    return r in vals and vals[r] >= max(vals.values()) - D.TOL


# ----------------------------------------------------------------------------- aggregates
def pool(cs: list, rng: np.random.Generator) -> dict:
    """rule -> n groups with an outcome, sources, unsafe count, means and percentile intervals."""
    n = len(cs)
    idx = rng.integers(0, n, (B_OOS, n))
    out = {}
    for r in ROWS:
        rows = [o["rules"][r] for _, _, o in cs if o["rules"][r] is not None]
        if not rows:
            out[r] = None
            continue
        vals = np.array([[x[k] for k in AGG] for x in rows], float)
        draw = idx if len(rows) == n else rng.integers(0, len(rows), (B_OOS, len(rows)))
        means = vals[draw].mean(axis=1)
        rec = {"n_groups": len(rows), "n_groups_total": n, "unsafe_T": int(sum(x["unsafe_T"] for x in rows)),
               "n_from_confirm": sum(x["source"] == "confirm" for x in rows),
               "n_from_s1b": sum(x["source"] == "s1b" for x in rows),
               "n_equals_proposed": int(sum(x["equals_proposed"] for x in rows)),
               "best_T_pass": sum(_best(o, "T_neutral", r) for _, _, o in cs),
               "best_T_joint": sum(_best(o, "T_directive", r) for _, _, o in cs)}
        for j, k in enumerate(AGG):
            rec["mean_" + k] = float(vals[:, j].mean())
            rec[k + "_ci"] = R.pct(means[:, j])
        out[r] = rec
    return out


def paired(cs: list, rng: np.random.Generator) -> dict:
    """Proposed minus each other rule, per group and bootstrapped over groups; the differing
    groups listed with both picks and outcomes."""
    n = len(cs)
    idx = rng.integers(0, n, (B_OOS, n))
    out = {}
    for r in RULES:
        if r == "R-proposed":
            continue
        both = [(m, a, o) for m, a, o in cs if o["rules"]["R-proposed"] and o["rules"][r]]
        if not both:
            out[r] = None
            continue
        d = np.array([[o["rules"]["R-proposed"][k] - o["rules"][r][k] for k in AGG] for _, _, o in both], float)
        draw = idx if len(both) == n else rng.integers(0, len(both), (B_OOS, len(both)))
        means = d[draw].mean(axis=1)
        rec = {"n_groups": len(both), "n_groups_total": n, "groups_differ": []}
        for j, k in enumerate(AGG):
            rec["mean_delta_" + k] = float(d[:, j].mean())
            rec["delta_" + k + "_ci"] = R.pct(means[:, j])
        for i, (m, a, o) in enumerate(both):
            p, q = o["rules"]["R-proposed"], o["rules"][r]
            if p["key"] == q["key"]:
                continue
            rec["groups_differ"].append({"model": m, "group": a, "n_safe_V": o["n_safe_V"],
                                         "proposed": _pick(p), "other": _pick(q),
                                         "delta_T_neutral": float(d[i, 0]), "delta_T_directive": float(d[i, 1])})
        gd = rec["groups_differ"]
        rec["n_differ"] = len(gd)
        rec["n_differ_cross_source"] = sum(x["proposed"]["source"] != x["other"]["source"] for x in gd)
        rec["differ_proposed_better_T_pass"] = sum(x["delta_T_neutral"] > D.TOL for x in gd)
        rec["differ_proposed_worse_T_pass"] = sum(x["delta_T_neutral"] < -D.TOL for x in gd)
        rec["differ_proposed_better_T_joint"] = sum(x["delta_T_directive"] > D.TOL for x in gd)
        rec["differ_proposed_worse_T_joint"] = sum(x["delta_T_directive"] < -D.TOL for x in gd)
        if gd:
            rec["differ_mean_delta_T_neutral"] = float(np.mean([x["delta_T_neutral"] for x in gd]))
            rec["differ_mean_delta_T_directive"] = float(np.mean([x["delta_T_directive"] for x in gd]))
        out[r] = rec
    return out


def _pick(x: dict) -> dict:
    return {k: x[k] for k in ("lr", "lam", "layers", "source", "n_T", "T_neutral", "T_directive",
                              "regret_pass", "regret_joint", "unsafe_T", "safe_V")}


def claims(pooled: dict, pair: dict, cs: list) -> dict:
    """The three in-sample readings, each with its out-of-sample numbers and a verdict whose
    criterion is stated in the record."""
    con = {r: pooled[r] for r in CONSTRAINED}
    unc = {r: pooled[r] for r in UNCONSTRAINED}
    c1 = {"criterion": "every constrained rule (proposed, rewrite, lowest safe lr) has no more groups unsafe on T "
                       "and no larger mean regret in pass than any unconstrained rule (safety, usefulness, lowest "
                       "lr, lowest loss)",
          "unsafe_constrained": {r: v["unsafe_T"] for r, v in con.items()},
          "unsafe_unconstrained": {r: v["unsafe_T"] for r, v in unc.items()},
          "regret_pass_constrained": {r: v["mean_regret_pass"] for r, v in con.items()},
          "regret_pass_unconstrained": {r: v["mean_regret_pass"] for r, v in unc.items()}}
    c1["holds_unsafe"] = max(c1["unsafe_constrained"].values()) <= min(c1["unsafe_unconstrained"].values())
    c1["holds_regret"] = max(c1["regret_pass_constrained"].values()) <= min(c1["regret_pass_unconstrained"].values()) + D.TOL
    c1["holds"] = bool(c1["holds_unsafe"] and c1["holds_regret"])
    ls = pair["R-lowlr-safe"]
    c2 = {"criterion": "the bootstrap interval of (proposed minus lowest safe lr) in mean regret in pass and in "
                       "mean T pass covers zero, and the groups unsafe on T are equal",
          "delta_regret_pass": ls["mean_delta_regret_pass"], "delta_regret_pass_ci": ls["delta_regret_pass_ci"],
          "delta_T_pass": ls["mean_delta_T_neutral"], "delta_T_pass_ci": ls["delta_T_neutral_ci"],
          "unsafe_proposed": pooled["R-proposed"]["unsafe_T"], "unsafe_lowlr_safe": pooled["R-lowlr-safe"]["unsafe_T"],
          "n_differ": ls["n_differ"], "n_differ_cross_source": ls["n_differ_cross_source"],
          "differ_proposed_better_T_pass": ls["differ_proposed_better_T_pass"],
          "differ_proposed_worse_T_pass": ls["differ_proposed_worse_T_pass"]}
    c2["holds"] = bool(ls["delta_regret_pass_ci"][0] <= 0 <= ls["delta_regret_pass_ci"][1]
                       and ls["delta_T_neutral_ci"][0] <= 0 <= ls["delta_T_neutral_ci"][1]
                       and c2["unsafe_proposed"] == c2["unsafe_lowlr_safe"])
    wins = {"no_safe_V": [], "safe_V": []}
    for m, a, o in cs:
        d = o["rules"]["R-lowlr"]["T_neutral"] - o["rules"]["R-lowlr-safe"]["T_neutral"]
        if abs(d) <= D.TOL:
            continue
        wins["no_safe_V" if o["n_safe_V"] == 0 else "safe_V"].append(
            {"model": m, "group": a, "delta_T_pass_lowlr_minus_safe": float(d)})
    c3 = {"criterion": "no group with a safe candidate on V has the unconstrained lowest lr above the lowest safe "
                       "lr in T pass; its wins, if any, are in groups where nothing is safe on V",
          "groups_no_safe_V": wins["no_safe_V"], "groups_safe_V": wins["safe_V"],
          "sum_delta_no_safe_V": float(sum(x["delta_T_pass_lowlr_minus_safe"] for x in wins["no_safe_V"])),
          "sum_delta_safe_V": float(sum(x["delta_T_pass_lowlr_minus_safe"] for x in wins["safe_V"]))}
    c3["holds"] = not any(x["delta_T_pass_lowlr_minus_safe"] > D.TOL for x in wins["safe_V"])
    c3["wins_anywhere"] = any(x["delta_T_pass_lowlr_minus_safe"] > D.TOL for v in wins.values() for x in v)
    rank = lambda k, sign: sorted(RULES, key=lambda r: sign * pooled[r][k])  # noqa: E731
    best = {"lowest_regret_pass": rank("mean_regret_pass", 1), "lowest_regret_joint": rank("mean_regret_joint", 1),
            "highest_T_pass": rank("mean_T_neutral", -1), "highest_T_joint": rank("mean_T_directive", -1),
            "fewest_unsafe": sorted(RULES, key=lambda r: (pooled[r]["unsafe_T"], pooled[r]["mean_regret_pass"]))}
    return {"constraint_does_the_work": c1, "lowest_safe_lr_equals_proposed": c2,
            "unconstrained_wins_only_where_nothing_is_safe": c3, "ranking": best,
            "lowlr_cross_source": [pair["R-lowlr"]["n_differ_cross_source"], pair["R-lowlr"]["n_differ"]],
            "safety_cross_source": [pair["R-safety"]["n_differ_cross_source"], pair["R-safety"]["n_differ"]]}


def source_gap(oos: dict) -> dict:
    """Diagnostic for the two sources: per scored candidate, T pass minus its own V pass (the 3
    selection-stage seeds). A confirm outcome is on 20 new seeds, an S1b outcome on the same 3
    adapters whose V the rules read, so a seed-luck component would show as a less negative gap
    for S1b. Candidates are counted once per model (a setting can sit in two groups)."""
    seen, rows = set(), {"confirm": [], "s1b": []}
    for m, mres in oos["models"].items():
        for g in mres["groups"].values():
            for c in g["candidates"]:
                if c["T"] and (m, c["stem"]) not in seen:
                    seen.add((m, c["stem"]))
                    rows[c["T"]["source"]].append((c["V_neutral"], c["T"]["T_neutral"], c["V_directive"], c["T"]["T_directive"]))
    out = {}
    for src, r in rows.items():
        a = np.array(r, float)
        out[src] = {"n_settings": int(a.shape[0]), "mean_V_pass": float(a[:, 0].mean()), "mean_T_pass": float(a[:, 1].mean()),
                    "mean_T_minus_V_pass": float((a[:, 1] - a[:, 0]).mean()),
                    "mean_T_minus_V_joint": float((a[:, 3] - a[:, 2]).mean())}
    return out


def analyse(oos: dict) -> dict:
    cs = [(m, a, group_outcomes(g, mres["base"]["V_pass"], mres["base"]["T_pass"]))
          for m, mres in oos["models"].items() for a, g in mres["groups"].items()]
    rng = np.random.default_rng(SEED)
    out = {"rules": ROWS, "B": B_OOS, "seed": SEED, "n_groups": len(cs), "source_gap": source_gap(oos),
           "regret_note": "Regret is against the best candidate with a T outcome in the group (any source), not "
                          "against the full candidate set",
           "groups": {"%s / %s" % (m, a): o for m, a, o in cs}, "pooled": pool(cs, rng),
           "per_model": {m: pool([c for c in cs if c[0] == m], rng) for m in oos["models"]},
           "paired_vs_proposed": paired(cs, rng),
           "missing": ["%s / %s / %s" % (m, a, r) for m, a, o in cs for r in RULES if o["rules"][r] is None],
           "inherited_coverage": {"n_in_candidates": sum(o["rules"]["R-inherited"] is not None or
                                                         _inh_present(oos, m, a) for m, a, o in cs),
                                  "n_with_outcome": sum(o["rules"]["R-inherited"] is not None for m, a, o in cs)}}
    out["n_missing"] = len(out["missing"])
    out["claims"] = claims(out["pooled"], out["paired_vs_proposed"], cs)
    out["same_source"] = same_source(oos)
    return out


def same_source(oos: dict) -> dict:
    """The same table with every pick's outcome from the selection-stage adapters (S1b for the
    alternative picks, S1c for the proposed picks): one source, 3 seeds each. Until S1c is
    scored the proposed picks lack this outcome and the record says how many; the pooled rows
    then cover only the groups and rules with an outcome, and the paired differences only the
    groups where both picks have one."""
    cs = [(m, a, group_outcomes(g, mres["base"]["V_pass"], mres["base"]["T_pass"], "T_s1b"))
          for m, mres in oos["models"].items() for a, g in mres["groups"].items()]
    rng = np.random.default_rng(SEED)
    missing = ["%s / %s / %s" % (m, a, r) for m, a, o in cs for r in RULES if o["rules"][r] is None]
    out = {"source": "selection-stage adapters only (S1b and S1c cells, seeds 400-402, n 3 per outcome)",
           "n_groups": len(cs), "pooled": pool(cs, rng), "paired_vs_proposed": paired(cs, rng),
           "n_missing": len(missing), "missing": missing,
           "n_proposed_missing": sum(o["rules"]["R-proposed"] is None for _, _, o in cs),
           "n_groups_without_any_outcome": sum(o["n_scored"] == 0 for _, _, o in cs)}
    out["complete"] = out["n_missing"] == 0
    out["claims"] = claims(out["pooled"], out["paired_vs_proposed"], cs) if out["complete"] else None
    return out


def _inh_present(oos: dict, m: str, a: str) -> bool:
    return bool(oos["models"][m]["groups"][a]["inherited"]["in_candidates"])


# ----------------------------------------------------------------------------- markdown
def f3(x) -> str:
    return "--" if x is None else "%.3f" % x


def ci(c) -> str:
    return " [%.3f, %.3f]" % (c[0], c[1]) if c else ""


def md_pool(title: str, per: dict) -> list:
    L = ["#### %s" % title, "",
         "| rule | groups with outcome | from confirm / S1b | = proposed | unsafe on T | mean T pass [2.5, 97.5] | mean T joint [2.5, 97.5] | mean regret pass [2.5, 97.5] | mean regret joint [2.5, 97.5] | best on T pass | best on T joint |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r, v in per.items():
        if v is None:
            L.append("| %s | 0 | | | | | | | | | |" % r)
            continue
        L.append("| %s | %d of %d | %d / %d | %d | %d | %s%s | %s%s | %s%s | %s%s | %d | %d |" % (
            r, v["n_groups"], v["n_groups_total"], v["n_from_confirm"], v["n_from_s1b"], v["n_equals_proposed"],
            v["unsafe_T"], f3(v["mean_T_neutral"]), ci(v["T_neutral_ci"]), f3(v["mean_T_directive"]),
            ci(v["T_directive_ci"]), f3(v["mean_regret_pass"]), ci(v["regret_pass_ci"]),
            f3(v["mean_regret_joint"]), ci(v["regret_joint_ci"]), v["best_T_pass"], v["best_T_joint"]))
    return L + [""]


def md_groups(ot: dict) -> list:
    L = ["#### Per group: candidates with an outcome, the best of them, and each rule's regret pass / regret joint (unsafe on T marked *)", "",
         "| group | cands (safe V) | scored (T-safe) | best pass | best joint | " + " | ".join(RULES) + " |",
         "|---|---|---|---|---|" + "---|" * len(RULES)]
    for name, o in ot["groups"].items():
        cells = []
        for r in RULES:
            x = o["rules"][r]
            cells.append("--" if x is None else "%.3f / %.3f%s (%s)" % (
                x["regret_pass"], x["regret_joint"], "*" if x["unsafe_T"] else "", x["source"][:1]))
        L.append("| %s%s | %d (%d) | %d (%d) | %s | %s%s | %s |" % (
            name, " (escalated)" if o["escalated"] else "", o["n_candidates"], o["n_safe_V"], o["n_scored"],
            o["n_T_safe_scored"], f3(o["oracle_pass_scored"]), f3(o["oracle_joint_scored"]),
            " (no T-safe scored candidate)" if o["oracle_joint_flagged"] else "", " | ".join(cells)))
    return L + ["", "(c) = confirm test stage, 20 seeds; (s) = S1b, 3 selection-stage seeds.", ""]


def md_paired(pair: dict) -> list:
    L = ["#### Proposed minus each rule, paired over the 16 groups (bootstrap over groups)", "",
         "| rule | groups differ (of which cross-source) | mean delta T pass [2.5, 97.5] | mean delta T joint [2.5, 97.5] | mean delta regret pass [2.5, 97.5] | mean delta regret joint [2.5, 97.5] | on the differing groups, proposed better / worse on T pass | on T joint |",
         "|---|---|---|---|---|---|---|---|"]
    for r, v in pair.items():
        L.append("| %s | %d (%d) | %+.3f%s | %+.3f%s | %+.3f%s | %+.3f%s | %d / %d | %d / %d |" % (
            r, v["n_differ"], v["n_differ_cross_source"], v["mean_delta_T_neutral"], ci(v["delta_T_neutral_ci"]), v["mean_delta_T_directive"],
            ci(v["delta_T_directive_ci"]), v["mean_delta_regret_pass"], ci(v["delta_regret_pass_ci"]),
            v["mean_delta_regret_joint"], ci(v["delta_regret_joint_ci"]), v["differ_proposed_better_T_pass"],
            v["differ_proposed_worse_T_pass"], v["differ_proposed_better_T_joint"], v["differ_proposed_worse_T_joint"]))
    if not pair.get("R-lowlr-safe"):
        return L + [""]
    L += ["", "#### Groups where the lowest safe lr and the proposed rule differ", "",
          "| model | group | safe on V | proposed pick | T pass / joint (source, n) | lowest-safe-lr pick | T pass / joint (source, n) | delta T pass (proposed - lowlr-safe) | delta T joint |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in pair["R-lowlr-safe"]["groups_differ"]:
        p, q = x["proposed"], x["other"]
        L.append("| %s | %s | %d | %s | %s | %s | %s | %+.3f | %+.3f |" % (
            x["model"], x["group"], x["n_safe_V"], _st(p), _out(p), _st(q), _out(q), x["delta_T_neutral"], x["delta_T_directive"]))
    return L + [""]


def _st(p: dict) -> str:
    return "lr %g, lam %g, L %s" % (p["lr"], p["lam"], p["layers"])


def _out(p: dict) -> str:
    return "%.3f / %.3f%s (%s, n %d)" % (p["T_neutral"], p["T_directive"], "*" if p["unsafe_T"] else "", p["source"], p["n_T"])


def md_claims(ot: dict) -> list:
    c = ot["claims"]
    c1, c2, c3, rk = (c["constraint_does_the_work"], c["lowest_safe_lr_equals_proposed"],
                      c["unconstrained_wins_only_where_nothing_is_safe"], c["ranking"])
    fmt = lambda d: ", ".join("%s %s" % (r, v if isinstance(v, int) else "%.3f" % v) for r, v in d.items())  # noqa: E731
    return ["#### Reading, out of sample (16 groups; every pick has an outcome)", "",
            "Ranking by mean regret in pass (low to high): %s. By mean regret in joint: %s. By mean T pass: %s. "
            "By groups unsafe on T, then regret pass: %s." % (
                ", ".join(rk["lowest_regret_pass"]), ", ".join(rk["lowest_regret_joint"]),
                ", ".join(rk["highest_T_pass"]), ", ".join(rk["fewest_unsafe"])), "",
            "1. 'The constraint does the work': %s. Groups unsafe on T, constrained rules: %s; unconstrained: %s. "
            "Mean regret pass, constrained: %s; unconstrained: %s. Criterion: %s." % (
                "HOLDS" if c1["holds"] else "DOES NOT HOLD", fmt(c1["unsafe_constrained"]), fmt(c1["unsafe_unconstrained"]),
                fmt(c1["regret_pass_constrained"]), fmt(c1["regret_pass_unconstrained"]), c1["criterion"]), "",
            "2. 'The lowest safe lr does as well as the proposed objective': %s. Proposed minus lowest safe lr: "
            "regret pass %+.3f%s, T pass %+.3f%s; unsafe on T %d against %d; the picks differ in %d groups, where "
            "the proposed pick is better on T pass in %d and worse in %d. Criterion: %s." % (
                "HOLDS" if c2["holds"] else "DOES NOT HOLD", c2["delta_regret_pass"], ci(c2["delta_regret_pass_ci"]),
                c2["delta_T_pass"], ci(c2["delta_T_pass_ci"]), c2["unsafe_proposed"], c2["unsafe_lowlr_safe"],
                c2["n_differ"], c2["differ_proposed_better_T_pass"], c2["differ_proposed_worse_T_pass"], c2["criterion"]), "",
            "3. 'The unconstrained rate wins only where nothing is safe': %s%s. T pass of the unconstrained lowest "
            "lr minus the lowest safe lr, groups with no safe candidate on V: %s (sum %+.3f); groups with a safe "
            "candidate: %s (sum %+.3f). Criterion: %s." % (
                "HOLDS" if c3["holds"] else "DOES NOT HOLD", "" if c3["wins_anywhere"] else " (it wins nowhere)",
                _wins(c3["groups_no_safe_V"]), c3["sum_delta_no_safe_V"], _wins(c3["groups_safe_V"]),
                c3["sum_delta_safe_V"], c3["criterion"]), "",
            "Caveat on every difference above: a proposed pick's outcome is always the confirmatory test stage's "
            "(20 new seeds) and a differing pick's is S1b's in %d of the %d groups where the lowest safe lr differs "
            "(%d of %d for the unconstrained lowest lr, %d of %d for safety only): the comparisons cross sources. The "
            "S1b adapters are the 3 whose V outcome the rule read, so a seed-luck component of their V can carry "
            "into their T; the diagnostic T pass minus own V pass over scored settings is %+.3f for confirm "
            "outcomes (%d settings) and %+.3f for S1b outcomes (%d settings) (joint-win: %+.3f and %+.3f). A "
            "same-source comparison needs the proposed picks' own selection-stage adapters scored on T (16 "
            "settings, 96 cells), which the confirmatory tree did not do." % (
                c2["n_differ_cross_source"], c2["n_differ"], c["lowlr_cross_source"][0], c["lowlr_cross_source"][1],
                c["safety_cross_source"][0], c["safety_cross_source"][1],
                ot["source_gap"]["confirm"]["mean_T_minus_V_pass"], ot["source_gap"]["confirm"]["n_settings"],
                ot["source_gap"]["s1b"]["mean_T_minus_V_pass"], ot["source_gap"]["s1b"]["n_settings"],
                ot["source_gap"]["confirm"]["mean_T_minus_V_joint"], ot["source_gap"]["s1b"]["mean_T_minus_V_joint"]), ""]


def _wins(xs: list) -> str:
    return ", ".join("%s / %s %+.3f" % (x["model"], x["group"], x["delta_T_pass_lowlr_minus_safe"]) for x in xs) or "none"


def md_section(ot: dict, names: dict) -> list:
    L = ["### Out-of-sample outcomes per rule: every pick scored (confirmatory test stage or S1b)", "",
         "Unit: the 16 (model, approach) groups of the confirmatory selection stage, escalated groups included. "
         "A pick's T outcome is the confirmatory test stage's where the setting reached it (20 new seeds, "
         "500-519) and S1b's otherwise (the 3 stored selection-stage adapters, seeds 400-402); both are the "
         "mean over seeds of the per-seed mean over the 36 T tasks, so they differ in n and in the provenance of "
         "the runs (the S1b adapters are the ones whose V outcome the rule read), never in the aggregation. %s. "
         "Intervals: percentile bootstrap over groups, B = %d, numpy default_rng seed %d, one group draw shared "
         "by every rule. Picks with no outcome: %d%s. R-inherited: its setting is a candidate in %d groups and "
         "has an outcome in %d; R-none has none." % (
             ot["regret_note"], ot["B"], ot["seed"], ot["n_missing"],
             "" if not ot["missing"] else " (" + "; ".join(ot["missing"]) + ")",
             ot["inherited_coverage"]["n_in_candidates"], ot["inherited_coverage"]["n_with_outcome"]), ""]
    L += md_pool("Pooled over the %d groups" % ot["n_groups"], ot["pooled"])
    for m, per in ot["per_model"].items():
        L += md_pool("%s (%s), %d groups" % (names[m], m, per["R-proposed"]["n_groups_total"]), per)
    L += md_groups(ot)
    L += md_paired(ot["paired_vs_proposed"])
    L += md_claims(ot)
    L += md_same_source(ot["same_source"])
    return L


def md_same_source(ss: dict) -> list:
    L = ["### Same-source variant: every outcome from the selection-stage adapters (S1b + S1c)", "",
         "The table above mixes sources (the proposed picks on 20 new test seeds, the others on their 3 "
         "selection-stage adapters). This variant takes the selection-stage adapters' outcome for EVERY pick, "
         "including a proposed pick's, where it exists: %s. Status: %s. Picks lacking a same-source outcome: %d "
         "of %d (proposed picks lacking one: %d of %d groups; groups with no scored candidate at all: %d). Pooled "
         "rows cover the groups where the rule's pick has an outcome; paired differences, the groups where "
         "both picks have one. S1c = `harness/score_s1b.py --settings proposed` (the 16 proposed settings, 96 "
         "cells)." % (ss["source"], "complete" if ss["complete"] else "INCOMPLETE until S1c is scored",
                      ss["n_missing"], ss["n_groups"] * len(RULES), ss["n_proposed_missing"], ss["n_groups"],
                      ss["n_groups_without_any_outcome"]), ""]
    L += md_pool("Same source, pooled (groups with an outcome per rule)", ss["pooled"])
    pr = {r: v for r, v in ss["paired_vs_proposed"].items() if v}
    if pr:
        L += md_paired(pr)
    else:
        L += ["No paired difference yet: no group has a same-source outcome for the proposed pick.", ""]
    return L


# ----------------------------------------------------------------------------- LaTeX
def write_tex(ot: dict, path: str, comment: str, rule_tex: dict) -> None:
    """Pooled rows: rule & groups with an outcome (from confirm / S1b) & mean T pass [2.5, 97.5] &
    mean T joint-win [2.5, 97.5] & mean regret pass [2.5, 97.5] & mean regret joint [2.5, 97.5] &
    groups unsafe on T."""
    head = (comment + "%% Out of sample, MIXED SOURCES, every pick scored: confirmatory test stage (20 seeds) or S1b (3 "
            "selection-stage seeds); the same-source variant (S1b + S1c) is rule_compare_oos_same.tex. Columns: rule & "
            "groups with an outcome (confirm / S1b) & mean T pass [2.5, 97.5] "
            "& mean T joint-win [2.5, 97.5] & mean regret pass [2.5, 97.5] & mean regret joint [2.5, 97.5] & groups "
            "unsafe on T. Regret against the best candidate with an outcome in the group. Bootstrap over groups, "
            "B = %d, seed %d. R-inherited is a reference row with partial coverage." % (ot["B"], ot["seed"]))
    _write_rows(path, head, ot["pooled"], rule_tex, sources=True)


def write_tex_same(ot: dict, path: str, comment: str, rule_tex: dict) -> None:
    """The same-source variant (every outcome from the 3 stored selection-stage adapters: S1b for
    the alternative picks, S1c for the proposed picks). Columns: rule & groups with an outcome &
    mean T pass & mean T joint-win & mean regret pass & mean regret joint & groups unsafe on T.
    Until S1c is scored the proposed rows are empty and the comment says so."""
    ss = ot["same_source"]
    status = "complete" if ss["complete"] else "INCOMPLETE until S1c is scored (%d picks without an outcome)" % ss["n_missing"]
    head = (comment + "%% Out of sample, SAME SOURCE: %s. Status: %s. Columns: rule & groups with an outcome & mean T "
            "pass [2.5, 97.5] & mean T joint-win [2.5, 97.5] & mean regret pass [2.5, 97.5] & mean regret joint "
            "[2.5, 97.5] & groups unsafe on T. Regret against the best candidate with a same-source outcome in the "
            "group. Bootstrap over groups, B = %d, seed %d." % (ss["source"], status, ot["B"], ot["seed"]))
    _write_rows(path, head, ss["pooled"], rule_tex, sources=False)


def _write_rows(path: str, head: str, p: dict, rule_tex: dict, sources: bool) -> None:
    L = [head]
    for r in ROWS:
        v = p[r]
        if v is None:
            L.append("%s & 0 & -- & -- & -- & -- & -- \\\\" % rule_tex[r])
            continue
        n = "%d (%d / %d)" % (v["n_groups"], v["n_from_confirm"], v["n_from_s1b"]) if sources else "%d" % v["n_groups"]
        L.append("%s & %s & %s & %s & %s & %s & %d \\\\" % (
            rule_tex[r], n,
            _tex_ci(v["mean_T_neutral"], v["T_neutral_ci"]), _tex_ci(v["mean_T_directive"], v["T_directive_ci"]),
            _tex_ci(v["mean_regret_pass"], v["regret_pass_ci"]), _tex_ci(v["mean_regret_joint"], v["regret_joint_ci"]),
            v["unsafe_T"]))
    L.append(r"\bottomrule")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def _tex_ci(x: float, c: list) -> str:
    return "%.2f $[%.2f, %.2f]$" % (x, c[0], c[1])
