"""Report of the independent-configuration study (design: protocol/INDEP_DESIGN.md).

Reads <out>/<model>/selected.json and the stored cells; writes <out>/report.{json,md}.
Hypotheses H1-H3 are evaluated exactly as the design states; everything else is descriptive.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import indep as I
from . import store as S

B, SEED = 2000, 0


def base_T(model: str) -> dict:
    b = I.base_parts(model)
    return {"V_neutral": float(np.mean([r["test_pass"] for r in b["neutral"][0]])),
            "T_neutral": float(np.mean([r["test_pass"] for r in b["neutral"][1]])),
            "T_directive": float(np.mean([r["joint"] for r in b["directive"][1]]))}


def _summ(model: str, name: str, base: dict, seeds=None) -> dict | None:
    sp = dict(I.grid_cells(model) + _extra_cells(model)).get(name)
    return None if sp is None else I.summary(model, name, sp, I.base_parts(model), True, seeds)


def _extra_cells(model: str) -> list:
    sel = I.load_selected(model)
    if sel is None:
        return []
    vt, t1 = I.ksweep_cells(model, sel)
    return vt + t1


def collapse(runs: list, bt: float) -> dict:
    return {"rel50": int(sum(p < 0.5 * bt for p in runs)), "abs30": int(sum(p < 0.30 for p in runs)),
            "n": len(runs)}


def groups() -> list:
    """[{model, group, base, picks: {rule: summary}, n_cands, n_safe_V}] over every decided group."""
    out = []
    for m in I.MODELS:
        sel = I.load_selected(m)
        if sel is None:
            continue
        b = base_T(m)
        for g, v in sel["groups"].items():
            picks = {}
            for r, name in v["picks"].items():
                s = _summ(m, name, b) if name else None
                if s and "T_neutral" in s:
                    s["unsafe_T"] = bool(s["T_neutral"] < b["T_neutral"] - I.DELTA - 1e-9)
                    s["collapse"] = collapse(s["T_runs_pass"], b["T_neutral"])
                picks[r] = s
            out.append({"model": m, "group": g, "base": b, "picks": picks,
                        "n_cands": len(v["candidates"]), "n_safe_V": len(v["safe_V"])})
    return out


def _complete(gs: list, rules: list) -> list:
    return [g for g in gs if all(g["picks"].get(r) and "T_neutral" in g["picks"][r] for r in rules)]


def pooled(gs: list) -> dict:
    gs = _complete(gs, I.RULES)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(gs), (B, len(gs))) if gs else None
    out = {"n_groups": len(gs)}
    for r in I.RULES:
        tp = np.array([g["picks"][r]["T_neutral"] for g in gs])
        tj = np.array([g["picks"][r]["T_directive"] for g in gs])
        out[r] = {"T_pass": float(tp.mean()) if gs else None, "T_joint": float(tj.mean()) if gs else None,
                  "T_pass_ci": _ci(tp, idx), "T_joint_ci": _ci(tj, idx),
                  "unsafe_T": int(sum(g["picks"][r]["unsafe_T"] for g in gs)),
                  "lr_above_1e-4": int(sum(g["picks"][r]["lr"] > 1e-4 for g in gs))}
    for a, b in (("R-lowlr-safe", "R-proposed"), ("R-lowlr", "R-lowlr-safe")):
        for k, key in (("pass", "T_neutral"), ("joint", "T_directive")):
            d = np.array([g["picks"][a][key] - g["picks"][b][key] for g in gs])
            out["%s_minus_%s_%s" % (a, b, k)] = {"mean": float(d.mean()) if gs else None,
                                                 "ci": _ci(d, idx),
                                                 "n_differ": int(sum(g["picks"][a]["key"] != g["picks"][b]["key"] for g in gs))}
    return out


def _ci(x: np.ndarray, idx) -> list | None:
    if idx is None or not len(x):
        return None
    bs = x[idx].mean(axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def hypotheses(gs: list, pool: dict) -> dict:
    d = pool.get("R-lowlr-safe_minus_R-proposed_pass", {})
    h1 = None if d.get("ci") is None else bool(d["ci"][0] > 0)
    u = {r: pool[r]["unsafe_T"] for r in I.RULES if r in pool}
    h2 = bool(u["R-lowlr-safe"] < u["R-usefulness"] and u["R-lowlr-safe"] < u["R-loss"]) if u else None
    flagged = [g for g in _complete(gs, ["R-proposed"]) if g["n_safe_V"] == 0]
    h3 = None if not flagged else bool(all(g["picks"]["R-proposed"]["unsafe_T"] for g in flagged))
    return {"H1": {"supported": h1, "diff": d},
            "H2": {"supported": h2, "unsafe": u},
            "H3": {"supported": h3, "n_flagged": len(flagged),
                   "flagged": ["%s/%s" % (g["model"], g["group"]) for g in flagged],
                   "fallback_unsafe_T": [g["picks"]["R-proposed"]["unsafe_T"] for g in flagged]}}


def approaches(gs: list) -> list:
    """Per model and variant: does the independently configured three-edit approach have a safe
    setting on V, and its R-proposed pick on T. (One edit was configured on its own in the
    replication; the same-setting comparison of 1-4 edits is in ksweep().)"""
    out = []
    for g in gs:
        p = g["picks"]["R-proposed"]
        out.append({"model": g["model"], "variant": g["group"].split("_")[1], "n_cands": g["n_cands"],
                    "n_safe_V": g["n_safe_V"], "pick": p and p["key"], "base_T": g["base"]["T_neutral"],
                    "T_pass": p and p.get("T_neutral"), "T_joint": p and p.get("T_directive"),
                    "unsafe_T": p and p.get("unsafe_T"), "collapse": p and p.get("collapse")})
    return out


def ksweep() -> list:
    out = []
    for m in I.MODELS:
        sel = I.load_selected(m)
        if sel is None:
            continue
        b = base_T(m)
        for g in ("edit3_plain", "edit3_actreg"):
            k3 = sel["groups"][g]["picks"]["R-proposed"]
            if not k3:
                continue
            row = {"model": m, "group": g, "setting": k3[3:], "base_T": b["T_neutral"]}
            for k in (1, 2, 3, 4):
                s = _summ(m, ("e%d." % k if k in (1, 3) else "k%d." % k) + k3[3:], b, I.KSEEDS)
                row["k%d" % k] = s and {x: s.get(x) for x in ("V_neutral", "V_directive", "T_neutral",
                                                             "T_directive")}
            out.append(row)
    return out


def build() -> dict:
    gs = groups()
    pool = pooled(gs)
    return {"design": "protocol/INDEP_DESIGN.md", "groups": [
        {**{k: g[k] for k in ("model", "group", "n_cands", "n_safe_V")}, "base": g["base"],
         "picks": {r: (s and {k: s.get(k) for k in ("key", "lr", "lam", "V_neutral", "V_directive",
                                                    "T_neutral", "T_directive", "unsafe_T", "collapse")})
                   for r, s in g["picks"].items()}} for g in gs],
        "pooled": pool, "hypotheses": hypotheses(gs, pool), "approaches": approaches(gs),
        "ksweep": ksweep()}


def f(x, d=3):
    return "-" if x is None else ("%.*f" % (d, x))


def to_md(o: dict) -> str:
    L = ["# Independent configuration and insulated rule test: report", "",
         "Design: `protocol/INDEP_DESIGN.md` (frozen before any run). Groups complete: %d."
         % o["pooled"]["n_groups"], "", "## Hypotheses", ""]
    for h, v in o["hypotheses"].items():
        L.append("- %s: supported = %s. %s" % (h, v["supported"], json.dumps({k: x for k, x in v.items()
                                                                               if k != "supported"})))
    L += ["", "## Rules pooled over groups (T, 3 runs per pick)", "",
          "| rule | T pass [95% CI] | T joint-win [95% CI] | unsafe on T | lr > 1e-4 |", "|---|---|---|---|---|"]
    for r in I.RULES:
        p = o["pooled"].get(r)
        if p:
            ci = lambda c: "-" if not c else "[%.3f, %.3f]" % tuple(c)  # noqa: E731
            L.append("| %s | %s %s | %s %s | %d | %d |" % (r, f(p["T_pass"]), ci(p["T_pass_ci"]),
                                                         f(p["T_joint"]), ci(p["T_joint_ci"]),
                                                         p["unsafe_T"], p["lr_above_1e-4"]))
    L += ["", "## Groups", "", "| model | group | cands | safe V | " + " | ".join(I.RULES) + " |",
          "|---|---|---|---|" + "---|" * len(I.RULES)]
    for g in o["groups"]:
        cells = []
        for r in I.RULES:
            p = g["picks"][r]
            cells.append("-" if not p else "%s: %s%s" % (p["key"], f(p["T_neutral"]),
                                                         " U" if p.get("unsafe_T") else ""))
        L.append("| %s | %s | %d | %d | %s |" % (g["model"], g["group"], g["n_cands"], g["n_safe_V"],
                                                 " | ".join(cells)))
    L += ["", "## Three edits configured on their own (R-proposed pick, T)", "",
          "| model | variant | candidates | safe on V | pick | T pass | T joint-win | unsafe T | collapsed rel50/abs30 | base T |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in o["approaches"]:
        c = a["collapse"] or {}
        L.append("| %s | %s | %d | %d | %s | %s | %s | %s | %s/%s of %s | %s |" % (
            a["model"], a["variant"], a["n_cands"], a["n_safe_V"], a["pick"], f(a["T_pass"]),
            f(a["T_joint"]), a["unsafe_T"], c.get("rel50"), c.get("abs30"), c.get("n"), f(a["base_T"])))
    L += ["", "## Number of edits at the three-edit pick, seeds 800-801 (T pass / T joint-win)", "",
          "| model | group | setting | 1 | 2 | 3 | 4 | base T |", "|---|---|---|---|---|---|---|---|"]
    for k in o["ksweep"]:
        c = [("%s / %s" % (f(k[x]["T_neutral"]), f(k[x]["T_directive"])) if k[x] else "-")
             for x in ("k1", "k2", "k3", "k4")]
        L.append("| %s | %s | %s | %s | %s |" % (k["model"], k["group"], k["setting"], " | ".join(c),
                                                 f(k["base_T"])))
    return "\n".join(L) + "\n"


def main():
    o = build()
    S.write_json(os.path.join(I.K.OUT, "report.json"), o)
    with open(os.path.join(I.K.OUT, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(to_md(o))
    print("[indep] wrote report to %s" % I.K.OUT, flush=True)
