"""The lowest-safe-learning-rate rule against the proposed rule and the unconstrained
lowest-lr rule (concern K3): per model and pooled outcomes, and the groups where the three
picks differ with the candidates' V pass values, so that the reading 'the constraint does
the work' is checked against the rule the manuscript text describes.
"""
from __future__ import annotations

import numpy as np

import rule_compare_data as D

THREE = ["R-proposed", "R-lowlr-safe", "R-lowlr"]
AGG = ("T_neutral", "T_directive", "regret_pass", "regret_joint")


def _cases(models: dict, kinds: tuple = ("group",)) -> list:
    return [(m, n, g) for m, mres in models.items() for n, g in mres["groups"].items()
            if g["kind"] in kinds and g["n_candidates"] > 1]


def per_scope(cases: list, rules: list) -> dict:
    """rule -> n groups, unsafe on T, means of the T outcomes and regrets, agreement with
    R-proposed, groups unsafe on T where no candidate was safe on V."""
    out = {}
    for r in rules:
        rows = [g for _, _, g in cases if g["rules"][r] is not None]
        xs = [g["rules"][r] for g in rows]
        out[r] = {"n_groups": len(rows), "unsafe_T": int(sum(x["unsafe_T"] for x in xs)),
                  "unsafe_T_no_safe_V": int(sum(x["unsafe_T"] and g["flags"]["n_safe_V"] == 0 for g, x in zip(rows, xs))),
                  **{"mean_" + k: float(np.mean([x[k] for x in xs])) for k in AGG},
                  "agree_proposed": float(np.mean([x["key"] == g["rules"]["R-proposed"]["key"] for g, x in zip(rows, xs)]))}
    return out


def reason(g: dict, base_v: float) -> str:
    rules, n_safe = g["rules"], g["flags"]["n_safe_V"]
    p, ls, lu = rules["R-proposed"], rules["R-lowlr-safe"], rules["R-lowlr"]
    lo = min(c["lr"] for c in g["candidates"])
    if n_safe == 0:
        return ("no candidate safe on V: proposed and lowest-safe-lr fall back to the highest V pass "
                "(lr %g); the unconstrained rule takes lr %g regardless of V" % (p["lr"], lo))
    safe_lrs = sorted({c["lr"] for c in g["candidates"] if D.is_safe(c, base_v)})
    parts = []
    if ls["key"] == p["key"]:
        parts.append("the lowest safe lr (%g) is also the safe set's max V joint-win" % ls["lr"])
    else:
        parts.append("the safe set spans lr %s; the objective picks lr %g, lam %g (V joint %.3f) over the lowest "
                     "safe lr %g, lam %g (V joint %.3f)" % (safe_lrs or "?", p["lr"], p["lam"], p["V_directive"],
                                                            ls["lr"], ls["lam"], ls["V_directive"]))
    if lu["key"] != ls["key"]:
        parts.append("the unconstrained lowest lr %g (lam %g) is %s on V (V pass %.3f)" % (
            lu["lr"], lu["lam"], "safe" if lu["safe_V"] else "unsafe", lu["V_neutral"]))
    return "; ".join(parts)


def diffs(models: dict) -> list:
    out = []
    for m, n, g in _cases(models, ("group", "escalated")):
        keys = {r: tuple(g["rules"][r]["key"]) for r in THREE}
        rec = {"model": m, "group": n, "kind": g["kind"], "n_candidates": g["n_candidates"],
               "n_safe_V": g["flags"]["n_safe_V"], "base_V_pass": models[m]["base"]["V_pass"],
               "all_agree": len(set(keys.values())) == 1,
               "picks": {r: {k: g["rules"][r][k] for k in ("lr", "lam", "layers", "V_neutral", "V_directive",
                                                              "T_neutral", "T_directive", "regret_pass",
                                                              "regret_joint", "unsafe_T", "safe_V")} for r in THREE},
               "candidates": [{k: c[k] for k in ("lr", "lam", "layers", "V_neutral", "V_directive", "T_neutral",
                                                 "T_directive")} for c in g["candidates"]]}
        rec["reason"] = reason(g, rec["base_V_pass"])
        out.append(rec)
    return out


def advantage(models: dict) -> dict:
    """Where the unconstrained lowest lr beats the lowest safe lr on T pass: the sum of the
    T-pass differences split by whether the group had a safe candidate on V."""
    out = {"no_safe_V": 0.0, "safe_V": 0.0, "groups_no_safe_V": [], "groups_safe_V": []}
    for m, n, g in _cases(models):
        d = g["rules"]["R-lowlr"]["T_neutral"] - g["rules"]["R-lowlr-safe"]["T_neutral"]
        if abs(d) <= D.TOL:
            continue
        key = "no_safe_V" if g["flags"]["n_safe_V"] == 0 else "safe_V"
        out[key] += d
        out["groups_" + key].append({"model": m, "group": n, "delta_T_pass_lowlr_minus_safe": float(d)})
    out["n_groups"] = len(_cases(models))
    for k in ("no_safe_V", "safe_V"):
        out["mean_delta_" + k] = out[k] / out["n_groups"]
    return out


def analyse(res: dict, rules: list) -> dict:
    models = res["models"]
    return {"rules": THREE,
            "pooled": per_scope(_cases(models), rules),
            "pooled_with_escalated": per_scope(_cases(models, ("group", "escalated")), rules),
            "per_model": {m: per_scope(_cases({m: mres}), rules) for m, mres in models.items()},
            "diffs": diffs(models), "advantage": advantage(models)}


# ----------------------------------------------------------------------------- output
def f3(x) -> str:
    return "--" if x is None else "%.3f" % x


def md_scope(title: str, per: dict) -> list:
    L = ["### %s" % title, "",
         "| rule | groups | unsafe on T | of which no safe V | mean T pass | mean T joint | mean regret pass | mean regret joint | agrees with proposed |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r, v in per.items():
        L.append("| %s | %d | %d | %d | %s | %s | %s | %s | %.2f |" % (
            r, v["n_groups"], v["unsafe_T"], v["unsafe_T_no_safe_V"], f3(v["mean_T_neutral"]), f3(v["mean_T_directive"]),
            f3(v["mean_regret_pass"]), f3(v["mean_regret_joint"]), v["agree_proposed"]))
    return L + [""]


def md_section(lw: dict, names: dict) -> list:
    L = ["## Lowest safe learning rate (K3): the rule the text describes, against the proposed rule and the "
         "unconstrained lowest lr", "",
         "R-lowlr-safe = the proposed rule's safe set, then the lowest learning rate (ties: highest V pass); "
         "no safe candidate: the proposed rule's fallback. R-lowlr (unconstrained) ignores V when choosing the "
         "rate. Aggregates over the multi-candidate groups of kind 'group' (the cross-model summary's 10), "
         "then including the escalated groups, then per model.", ""]
    L += md_scope("Pooled (10 groups)", lw["pooled"])
    L += md_scope("Pooled including the escalated groups", lw["pooled_with_escalated"])
    for m, per in lw["per_model"].items():
        L += md_scope("%s (%s)" % (names[m], m), per)
    a = lw["advantage"]
    L += ["### Where the unconstrained lowest lr differs from the lowest safe lr on T pass", "",
          "Sum over the 10 groups of (T pass of R-lowlr - T pass of R-lowlr-safe): %+.3f in groups with no safe "
          "candidate on V (%s), %+.3f in groups with a safe candidate (%s); mean per group %+.3f and %+.3f." % (
              a["no_safe_V"], ", ".join("%s / %s %+.3f" % (x["model"], x["group"], x["delta_T_pass_lowlr_minus_safe"])
                                        for x in a["groups_no_safe_V"]) or "none",
              a["safe_V"], ", ".join("%s / %s %+.3f" % (x["model"], x["group"], x["delta_T_pass_lowlr_minus_safe"])
                                     for x in a["groups_safe_V"]) or "none",
              a["mean_delta_no_safe_V"], a["mean_delta_safe_V"]), "",
          "### Groups where the three picks differ", ""]
    for d in lw["diffs"]:
        if d["all_agree"]:
            continue
        L += ["#### %s / %s (%s): %d candidates, %d safe on V (base V pass %.3f)" % (
            d["model"], d["group"], d["kind"], d["n_candidates"], d["n_safe_V"], d["base_V_pass"]),
              "", "Why: " + d["reason"], "",
              "| rule | pick | V pass | V joint | safe on V | T pass | T joint | regret pass | regret joint | unsafe on T |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in THREE:
            p = d["picks"][r]
            L.append("| %s | lr %g, lam %g, L %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r, p["lr"], p["lam"], p["layers"], f3(p["V_neutral"]), f3(p["V_directive"]), "yes" if p["safe_V"] else "no",
                f3(p["T_neutral"]), f3(p["T_directive"]), f3(p["regret_pass"]), f3(p["regret_joint"]),
                "yes" if p["unsafe_T"] else "no"))
        L += ["", "| candidate | V pass | V joint | T pass | T joint |", "|---|---|---|---|---|"]
        L += ["| lr %g, lam %g, L %s | %s | %s | %s | %s |" % (c["lr"], c["lam"], c["layers"], f3(c["V_neutral"]),
                                                              f3(c["V_directive"]), f3(c["T_neutral"]), f3(c["T_directive"]))
              for c in d["candidates"]]
        L.append("")
    return L


def write_tex(lw: dict, path: str, comment: str, names: dict, appr: dict, rule_tex: dict) -> None:
    """Per multi-candidate group: the three rules' picks with T pass and both regrets; then
    the pooled rows of the 10 groups."""
    L = [comment + "%% Columns: model & approach & candidates (safe on V) & proposed: lr, lambda, T pass, regret pass / "
         "joint & lowest safe lr: same & lowest lr unconstrained: same. Pooled rows: mean T pass and mean regrets."]
    for d in lw["diffs"]:
        label = appr[d["group"].replace(" (escalated)", "")] + (" (esc.)" if d["kind"] == "escalated" else "")
        cells = []
        for r in THREE:
            p = d["picks"][r]
            cells.append("%s, %s & %.2f & %.2f / %.2f" % (p["lr"], "--" if p["lam"] == 0 else "%g" % p["lam"],
                                                        p["T_neutral"], p["regret_pass"], p["regret_joint"]))
        L.append("%s & %s & %d (%d) & %s \\\\" % (names[d["model"]], label, d["n_candidates"], d["n_safe_V"], " & ".join(cells)))
    L.append(r"\midrule")
    pooled = lw["pooled"]
    L.append("Pooled (%d groups) & & & %s \\\\" % (pooled["R-proposed"]["n_groups"], " & ".join(
        "unsafe %d & %.2f & %.3f / %.3f" % (pooled[r]["unsafe_T"], pooled[r]["mean_T_neutral"],
                                           pooled[r]["mean_regret_pass"], pooled[r]["mean_regret_joint"]) for r in THREE)))
    L.append(r"\bottomrule")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
