"""The frozen confirmatory analysis of paper 2 (plan §4, §6). Written before any data.

    python -m actreg2.analysis                  # writes runs/RESULTS.json and runs/RESULTS.md

Unit of analysis: the training run (seed). A run's value is its cell mean over the bench
tasks. Arms of the same seed are paired (same data order, same sham direction draw).
Deterministic comparators (base neutral, prompt-only) contribute one value.

Confirmatory family, Holm over H1-H5 at alpha = .05:
  H1  F2: probe@sel - task-only > 0, neutral pass                       one-sided paired t
  H2  pooled F1+F2: [probe@sel - probe@sat] - [sham@sel - sham@sat] > 0   one-sided t
  H3  F2: task-only - prompt-only > 0, directive joint-win               one-sided t
  H4  |anchor(F2) - anchor(F1)| < 0.20, paired by seed                    TOST
  H5  |task-only(F2) - task-only(F1)| < 0.10, directive joint-win         TOST
TOST p = max of its two one-sided p-values. Holm always counts all five hypotheses, including
any declared not applicable (the conservative choice). A failed H5 is read as "difference
demonstrated" only if the 95% CI of the paired difference excludes 0, else "inconclusive".
Sensitivity analyses (reported, never decisive): Wilcoxon signed-rank for H1-H3; for H4/H5
a Welch two-sample TOST (seed pairing across families is bookkeeping only) and a
Wilcoxon TOST on differences shifted by the bound.

Outcome-neutral checks (plan §4.1) and the interpretation grid are applied mechanically;
their text is fixed here, before data.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

from . import config as K
from . import design as D
from . import gate as G
from . import store as S

GRID = [  # (H3, H5, H1) -> reading; None matches anything; "na" = H1 not applicable.
    # Plan §4, fixed before data. The first matching row is the reading.
    ((True, True, True), "The directive gain comes from the training data and the anchor "
     "from the objective; neither is specific to the edit paper 1 used."),
    ((True, True, False), "The directive gain is architecture-free, but the anchor is a "
     "property of the one-layer residual edit."),
    ((True, True, "na"), "The directive gain is architecture-free; the anchor question does "
     "not arise in F2, because F2's task-only arm does not collapse."),
    ((True, "demonstrated", None), "The architecture carries part of the directive gain; "
     "the architecture caveat is confirmed in its strong form."),
    ((True, "inconclusive", None), "The fine-tune carries the directive gain, but whether it "
     "depends on the architecture is inconclusive at this sample size."),
    ((False, None, None), "In F2, fine-tuning does not add to the directive prompt; "
     "paper 1's directive gain is family-specific."),
]


# --------------------------------------------------------------------------- loading
def parse_arm(arm: str) -> dict | None:
    parts = arm.split("__")
    if len(parts) != 7:
        return None
    model, fam, obj, gate, lam, lr, seed = parts
    return {"model": model, "family": fam, "objective": obj,
            "gate": None if gate == "nogate" else gate, "lam": float(lam[3:]),
            "lr": float(lr[2:]), "seed": int(seed[1:])}


def load_cells(model: str, frozen: dict, allow_smoke: bool = False) -> dict:
    """{(family, objective, gate, prompt): {seed: summary}} plus deterministic arms."""
    cdir = os.path.join(K.OUT, model, "cells")
    out = defaultdict(dict)
    want_sha = S.sha(frozen)
    n = int(frozen["n_confirm"])
    lo = K.SEEDS["confirm"][0]
    if not os.path.isdir(cdir):
        return out
    from .design import seeds_for
    fam_ok = {}

    def ok_seeds(fam):
        if fam not in fam_ok:
            if model == K.PRIMARY_MODEL and fam in ("F1", "F2"):
                fam_ok[fam] = set(seeds_for(model, fam, lo, n))
            elif fam == "F3":
                ex = K.SEEDS["explore"]
                fam_ok[fam] = set(seeds_for(model, fam, ex[0], len(ex)))
            else:
                rq = K.SEEDS["rq3"]
                fam_ok[fam] = set(seeds_for(model, fam, rq[0], len(rq)))
        return fam_ok[fam]
    for fn in sorted(os.listdir(cdir)):
        if not fn.startswith("bench__") or not fn.endswith(".json"):
            continue
        c = S.read_json(os.path.join(cdir, fn))
        m = c["meta"]
        job = m["job"]
        arm = job["arm"]
        a = parse_arm(arm) if arm not in ("base", "incontext") else None
        if a is not None:
            # decide membership BEFORE any other check: pilot and calibration outputs share
            # the directory but never enter the sample
            # excluded (non-finite) groups and their replacements follow the same rule as
            # the runner (design.seeds_for)
            if a["seed"] not in ok_seeds(a["family"]):
                continue
        if m.get("smoke") and not allow_smoke:
            raise SystemExit("REFUSING: smoke cell in the analysis: %s" % fn)
        if m.get("frozen_sha") != want_sha:
            raise SystemExit("REFUSING: %s was produced under a different frozen design" % fn)
        if a is None:
            out[(arm, None, None, job["prompt"])]["det"] = c["summary"]
            continue
        out[(a["family"], a["objective"], a["gate"], job["prompt"])][a["seed"]] = c["summary"]
    return out


def series(cells, fam, obj, gate, prompt, metric):
    """{seed: value}. A run whose metric is undefined (e.g. mean_red when every generation
    was unscoreable) is left out of that metric only, never out of pass or joint."""
    d = cells.get((fam, obj, gate, prompt), {})
    return {s: v[metric] for s, v in d.items() if s != "det" and v.get(metric) is not None}


def det(cells, arm, prompt, metric):
    d = cells.get((arm, None, None, prompt), {})
    return d["det"][metric] if "det" in d else None


def paired(a: dict, b) -> np.ndarray:
    """a - b per seed; b is a dict of seeds or a scalar (deterministic comparator)."""
    if isinstance(b, dict):
        common = sorted(set(a) & set(b))
        return np.array([a[s] - b[s] for s in common], dtype=float)
    return np.array([a[s] - b for s in sorted(a)], dtype=float)


# --------------------------------------------------------------------------- tests
def one_sided(d: np.ndarray) -> dict:
    d = np.asarray(d, float)
    out = {"n": int(len(d)), "mean": float(d.mean()) if len(d) else None,
           "sd": float(d.std(ddof=1)) if len(d) > 1 else None,
           "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum())}
    if len(d) < 2 or np.all(d == d[0]):
        out.update(p=float("nan") if len(d) < 2 else (0.0 if d[0] > 0 else 1.0),
                   ci95=None, wilcoxon_p=None)
        return out
    t = stats.ttest_1samp(d, 0.0, alternative="greater")
    se = d.std(ddof=1) / np.sqrt(len(d))
    tc = stats.t.ppf(0.975, len(d) - 1)
    out.update(t=float(t.statistic), p=float(t.pvalue),
               ci95=[float(d.mean() - tc * se), float(d.mean() + tc * se)])
    try:
        out["wilcoxon_p"] = float(stats.wilcoxon(d, alternative="greater").pvalue)
    except ValueError:
        out["wilcoxon_p"] = None
    return out


def tost(d: np.ndarray, bound: float) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    out = {"n": n, "bound": bound, "mean": float(d.mean()) if n else None}
    if n < 2:
        out["p"] = float("nan")
        return out
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        out["p"] = 0.0 if abs(d.mean()) < bound else 1.0
        return out
    p_lo = 1 - stats.t.cdf((d.mean() + bound) / se, n - 1)   # H0: mean <= -bound
    p_hi = stats.t.cdf((d.mean() - bound) / se, n - 1)       # H0: mean >= +bound
    tc = stats.t.ppf(0.95, n - 1)
    t975 = stats.t.ppf(0.975, n - 1)
    out.update(sd=float(d.std(ddof=1)), p_lower=float(p_lo), p_upper=float(p_hi),
               p=float(max(p_lo, p_hi)),
               ci90=[float(d.mean() - tc * se), float(d.mean() + tc * se)],
               ci95=[float(d.mean() - t975 * se), float(d.mean() + t975 * se)])
    try:
        wl = stats.wilcoxon(d + bound, alternative="greater").pvalue
        wu = stats.wilcoxon(d - bound, alternative="less").pvalue
        out["wilcoxon_tost_p"] = float(max(wl, wu))
    except ValueError:
        out["wilcoxon_tost_p"] = None
    return out


def welch_tost(a: np.ndarray, b: np.ndarray, bound: float) -> dict:
    """Two-sample (unpaired) TOST on mean(a) - mean(b), Welch-Satterthwaite df."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"p": float("nan")}
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1
    diff = a.mean() - b.mean()
    if se == 0:
        return {"diff": float(diff), "p": 0.0 if abs(diff) < bound else 1.0}
    p_lo = 1 - stats.t.cdf((diff + bound) / se, df)
    p_hi = stats.t.cdf((diff - bound) / se, df)
    return {"diff": float(diff), "df": float(df), "p": float(max(p_lo, p_hi))}


def holm(pvals: dict, alpha: float = K.ALPHA) -> dict:
    items = sorted(((p if p == p else 1.0), h) for h, p in pvals.items())
    m, out, stop = len(items), {}, False
    for i, (p, h) in enumerate(items):
        thr = alpha / (m - i)
        rej = (not stop) and p <= thr
        stop = stop or not rej
        out[h] = {"p": p, "holm_threshold": thr, "reject": bool(rej)}
    return out


# --------------------------------------------------------------------------- checks
def gate_check(model: str, frozen: dict, cells_dir_filter=None) -> dict:
    """Check 3, per run: every lambda>0 cell's adapter must record the frozen tau and an
    achieved corpus-mean gate within GATE_TOL of its target."""
    cdir = os.path.join(K.OUT, model, "cells")
    rows, bad = 0, []
    taus = frozen["taus"][model]
    for fn in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
        if not fn.startswith("bench__"):
            continue
        m = S.read_json(os.path.join(cdir, fn))["meta"]
        a = parse_arm(m["job"]["arm"]) if m["job"]["arm"] not in ("base", "incontext") else None
        if a is None or a["gate"] is None or m.get("frozen_sha") != S.sha(frozen):
            continue
        rows += 1
        ach, tau = m.get("adapter_achieved_gate"), m.get("adapter_tau")
        tgt = K.GATE_TARGETS[a["gate"]]
        if ach is None or abs(ach - tgt) > K.GATE_TOL or tau != taus[a["gate"]]:
            bad.append({"cell": fn, "achieved": ach, "target": tgt, "tau": tau})
    return {"ok": rows > 0 and not bad, "n_cells_checked": rows, "failures": bad[:20]}


def divergence_check(model: str, families, seeds) -> dict:
    seen = {}
    for r in S.ledger_records():
        if r.get("kind") == "distinct" and r.get("model") == model:
            seen[(r["family"], r["seed"])] = r["min_diff"]
    missing = [(f, s) for f in families for s in seeds if (f, s) not in seen]
    zero = [k for k, v in seen.items() if v <= 0]
    return {"ok": not missing and not zero, "n_checked": len(seen),
            "missing": [list(x) for x in missing][:10], "zero": [list(x) for x in zero]}


# --------------------------------------------------------------------------- main
def analyze(frozen: dict | None = None, allow_smoke: bool = False) -> dict:
    fz = frozen if frozen is not None else D.load_frozen()
    m0 = K.PRIMARY_MODEL
    c = load_cells(m0, fz, allow_smoke)
    P = lambda fam, obj, gate, prompt="neutral", metric="pass": series(c, fam, obj, gate,
                                                                         prompt, metric)
    base_n = det(c, "base", "neutral", "pass")
    prompt_only = det(c, "base", "directive", "joint")
    res = {"n_confirm": fz["n_confirm"], "frozen_sha": S.sha(fz), "hypotheses": {},
           "checks": {}, "secondary": {}}

    anchor = {f: paired(P(f, "probe", "sel"), P(f, "task", None)) for f in ("F1", "F2")}
    anchor_by_seed = {f: {s: P(f, "probe", "sel")[s] - P(f, "task", None)[s]
                          for s in set(P(f, "probe", "sel")) & set(P(f, "task", None))}
                      for f in ("F1", "F2")}
    did = {}
    for f in ("F1", "F2"):
        ps, pt, ss, st = (P(f, "probe", "sel"), P(f, "probe", "sat"), P(f, "sham", "sel"),
                          P(f, "sham", "sat"))
        common = sorted(set(ps) & set(pt) & set(ss) & set(st))
        did[f] = np.array([(ps[s] - pt[s]) - (ss[s] - st[s]) for s in common])
    task_dir = {f: P(f, "task", None, "directive", "joint") for f in ("F1", "F2")}

    H = res["hypotheses"]
    H["H1"] = one_sided(anchor["F2"])
    H["H2"] = one_sided(np.concatenate([did["F1"], did["F2"]]))
    H["H3"] = one_sided(paired(task_dir["F2"], prompt_only)) if prompt_only is not None else {"p": float("nan")}
    H["H4"] = tost(paired(anchor_by_seed["F2"], anchor_by_seed["F1"]), K.SESOI["H4"])
    H["H4"]["welch_tost"] = welch_tost(anchor["F2"], anchor["F1"], K.SESOI["H4"])
    H["H5"] = tost(paired(task_dir["F2"], task_dir["F1"]), K.SESOI["H5"])
    H["H5"]["welch_tost"] = welch_tost(np.array(list(task_dir["F2"].values())),
                                       np.array(list(task_dir["F1"].values())), K.SESOI["H5"])

    # ---- outcome-neutral checks (plan §4.1)
    ck = res["checks"]
    pc = one_sided(anchor["F1"])
    ck["1_positive_control"] = {"ok": bool(pc.get("p", 1) < K.POSITIVE_CONTROL_ALPHA), **pc}
    f2_task = P("F2", "task", None)
    gap = (base_n - float(np.mean(list(f2_task.values())))) if (base_n is not None and f2_task) else None
    ck["2_f2_collapse_exists"] = {"ok": bool(gap is not None and gap >= K.COLLAPSE_MARGIN - 1e-9),
                                  "base_neutral_pass": base_n, "gap": gap,
                                  "required": K.COLLAPSE_MARGIN,
                                  "note": None if gap is not None else
                                  "F2 task-only or base cells missing; not evaluable yet"}
    ck["3_gate_health"] = gate_check(m0, fz)
    seeds = sorted(set().union(*[set(P(f, "task", None)) for f in ("F1", "F2")]))
    ck["4_adapter_divergence"] = divergence_check(m0, ("F1", "F2"), seeds)
    res["excluded_nonfinite_groups"] = {f: sorted(S.excluded_seeds(m0, f)) for f in ("F1", "F2")}

    # ---- Holm and applicability
    na = set()
    if not ck["2_f2_collapse_exists"]["ok"]:
        na |= {"H1", "H4"}
    pv = {h: H[h].get("p", float("nan")) for h in H}
    hm = holm(pv)                    # all five always count (conservative)
    for h in H:
        H[h].update(hm[h])
        if h in na:
            H[h]["status"] = "not applicable (outcome-neutral check 2 failed: no F2 collapse)"
        else:
            H[h]["status"] = "supported" if hm[h]["reject"] else "not supported"
    ci = H["H5"].get("ci95")
    if H["H5"]["status"] == "not supported":
        H["H5"]["difference"] = ("demonstrated" if ci and (ci[0] > 0 or ci[1] < 0)
                                 else "inconclusive")
    res["interpretable_as_transfer"] = bool(ck["1_positive_control"]["ok"])

    held = {h: (H[h].get("status") == "supported") for h in H}
    h5 = True if held["H5"] else H["H5"].get("difference", "inconclusive")
    # when H1 is not applicable the grid row is chosen with H1 as "any"
    key = (held["H3"], h5, "na" if "H1" in na else held["H1"])
    reading = None
    for pat, text in GRID:
        if all(p is None or p == k for p, k in zip(pat, key)):
            reading = text
            break
    if "H1" in na and not reading.endswith("does not collapse."):
        reading += (" F2's task-only arm does not collapse, so the anchor question does not "
                    "arise in F2.")
    res["reading"] = reading

    # ---- secondary (no Holm)
    sc = res["secondary"]
    sc["H2_by_family"] = {f: one_sided(did[f]) for f in did}
    if len(did["F1"]) > 1 and len(did["F2"]) > 1:
        a2, a1 = did["F2"], did["F1"]
        w = stats.ttest_ind(a2, a1, equal_var=False)
        diff = float(a2.mean() - a1.mean())
        v2, v1 = a2.var(ddof=1) / len(a2), a1.var(ddof=1) / len(a1)
        se = float(np.sqrt(v2 + v1))
        df = (v2 + v1) ** 2 / (v2 ** 2 / (len(a2) - 1) + v1 ** 2 / (len(a1) - 1)) if se > 0 else 1.0
        tq = float(stats.t.ppf(0.975, df))
        sc["H2_family_interaction"] = {"diff_F2_minus_F1": diff, "welch_p_two_sided": float(w.pvalue),
                                       "welch_df": float(df), "ci95": [diff - tq * se, diff + tq * se]}
    if prompt_only is not None:
        sc["H3_in_F1_replication"] = one_sided(paired(task_dir["F1"], prompt_only))
    for f in ("F1", "F2"):
        sc["probe_minus_sham_sel_%s" % f] = one_sided(paired(P(f, "probe", "sel"), P(f, "sham", "sel")))
        if base_n is not None:
            runs = P(f, "probe", "sel")
            sc["preservation_%s" % f] = {
                arm: "%d/%d" % (sum(v >= base_n - K.PRESERVE_MARGIN - 1e-9 for v in P(f, o, g).values()),
                                len(P(f, o, g)))
                for arm, (o, g) in {"probe_sel": ("probe", "sel"), "sham_sel": ("sham", "sel"),
                                    "task": ("task", None)}.items()}
            del runs
        base_red = det(c, "base", "neutral", "mean_red")
        if base_red is not None:
            sc["write_alone_mean_red_%s" % f] = one_sided(paired(P(f, "probe", "sel", "neutral", "mean_red"), base_red))
        base_joint = det(c, "base", "neutral", "joint")
        if base_joint is not None:
            sc["write_alone_joint_%s" % f] = one_sided(paired(P(f, "probe", "sel", "neutral", "joint"), base_joint))
        if prompt_only is not None:
            sc["package_minus_prompt_only_%s" % f] = one_sided(paired(P(f, "probe", "sel", "directive", "joint"), prompt_only))
    ic = det(c, "incontext", "directive", "joint")
    if ic is not None:
        sc["incontext_directive_joint"] = {"value": ic, "prompt_only": prompt_only,
                                           "task_only_F1_mean": float(np.mean(list(task_dir["F1"].values()))) if task_dir["F1"] else None,
                                           "task_only_F2_mean": float(np.mean(list(task_dir["F2"].values()))) if task_dir["F2"] else None}
    rq3 = {}
    for m in ("qwen7b", "sc2_3b", "granite3b"):
        cm = load_cells(m, fz, allow_smoke)
        if not cm:
            continue
        bn = det(cm, "base", "neutral", "pass")
        pr = series(cm, "F1", "probe", "sel", "neutral", "pass")
        tk = series(cm, "F1", "task", None, "neutral", "pass")
        sh = series(cm, "F1", "sham", "sel", "neutral", "pass")
        rq3[m] = {"base_neutral_pass": bn, "anchor": one_sided(paired(pr, tk)),
                  "probe_minus_sham": one_sided(paired(pr, sh)),
                  "preservation_probe": "%d/%d" % (sum(v >= bn - K.PRESERVE_MARGIN - 1e-9 for v in pr.values()), len(pr)) if bn is not None else None}
    sc["rq3"] = rq3
    return res


def to_markdown(res: dict) -> str:
    L = ["# Paper 2 confirmatory results (generated by `actreg2.analysis`; do not edit)", "",
         "Frozen design SHA `%s`, n = %s runs per cell." % (res["frozen_sha"], res["n_confirm"]), "",
         "## Outcome-neutral checks", ""]
    for k, v in res["checks"].items():
        L.append("- %s: **%s**" % (k, "pass" if v.get("ok") else "FAIL"))
    L += ["", "## Confirmatory hypotheses (Holm over H1-H5)", "",
          "| H | estimate | n | p | Holm threshold | status |", "|---|---|---|---|---|---|"]
    for h, v in res["hypotheses"].items():
        est = v.get("mean")
        L.append("| %s | %s | %s | %s | %s | %s |" % (
            h, "%+.3f" % est if est is not None else "n/a", v.get("n"),
            "%.4g" % v["p"] if isinstance(v.get("p"), float) and v["p"] == v["p"] else "n/a",
            "%.4g" % v["holm_threshold"] if "holm_threshold" in v else "n/a", v.get("status")))
    L += ["", "Interpretable as tests of transfer: %s" % res["interpretable_as_transfer"],
          "", "**Pre-registered reading:** %s" % res["reading"], "",
          "## Secondary (no multiplicity correction)", "", "```",
          json.dumps(res["secondary"], indent=1, default=str), "```"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    res = analyze()
    S.write_json(os.path.join(K.OUT, "RESULTS.json"), res)
    open(os.path.join(K.OUT, "RESULTS.md"), "w", encoding="utf-8").write(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
