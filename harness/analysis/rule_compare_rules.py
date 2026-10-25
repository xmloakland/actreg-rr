"""Selection rules, bootstrap and budget analyses for rule_compare.py.

Every rule receives the same candidate summaries (see rule_compare_data.summarize) and a
context {bV, bT, inherited}; a rule may read only V quantities (the two oracles read T and
are upper bounds, not rules; the inherited rule is a fixed reference setting; R-loss reads
only the runs' training logs). Ties are
broken as select_config.py does: higher objective rounded to six decimals, then a one-edit
setting before a three-edit one, then the smaller lambda, then the lower learning rate.
"""
from __future__ import annotations

import numpy as np

import rule_compare_data as D

RULES = ["R-inherited", "R-proposed", "R-rewrite", "R-safety", "R-usefulness", "R-lowlr",
         "R-lowlr-safe", "R-loss", "R-none", "oracle_pass", "oracle_joint"]
PICKERS = [r for r in RULES if r != "R-none"]            # rules that name one cell
SELECTORS = ["R-proposed", "R-rewrite", "R-safety", "R-usefulness", "R-lowlr", "R-lowlr-safe",
             "R-loss"]                                   # data-driven, no T
OOS_RULES = ["R-proposed", "R-rewrite", "R-safety", "R-usefulness", "R-lowlr", "R-lowlr-safe",
             "R-loss", "R-none"]
REWRITE_MAX = 0.5          # R-rewrite: V share of neutral outputs identical to the base's <= 0.5
K_BUDGET = 5               # runs per candidate in each bootstrap draw
B_BOOT = 1000
B_CURVE = 2000
SEED = 0
STATUS = {"R-inherited": "reference: the main study's rule, applied before V existed (a different "
                         "information set; not a competitor)",
          "R-proposed": "pre-specified for the confirmatory tree (written after these stored "
                        "runs were seen: in-sample here)",
          "R-rewrite": "post hoc (its 0.5 identity threshold was chosen after the 89%/97% "
                       "unchanged figures of the selected settings were known)"}
DEFINITIONS = {
    "R-inherited": "reference, not a competitor: the main study's development-split rule "
                   "(argmax of dev joint-win then dev mean_red at the stored grid, calib_F1/F2.json; "
                   "lr 1e-3 for edits), applied before V existed; a plain approach takes its ActReg "
                   "counterpart's lr with lambda 0; it sees neither V nor T",
    "R-proposed": "safe set = candidates with V neutral pass >= base V pass - 0.05; among them max V "
                  "directive joint-win; no safe setting -> max V neutral pass (flagged); escalation = "
                  "the three-edit settings join an edit approach's candidates when no one-edit "
                  "setting is safe (reported as the '(escalated)' groups)",
    "R-rewrite": "R-proposed's safe set, further restricted to V identity share <= %.1f (share of "
                 "neutral outputs identical to the base model's neutral output after strip()); "
                 "max V directive joint-win; if the restriction empties the safe set, R-proposed's "
                 "pick; no safe setting -> max V neutral pass" % REWRITE_MAX,
    "R-safety": "max V neutral pass, no constraint",
    "R-usefulness": "max V directive joint-win, no constraint",
    "R-lowlr": "lowest lr, unconstrained: the lowest learning rate in the whole candidate set (no "
               "correctness filter); among its settings max V neutral pass",
    "R-lowlr-safe": "lowest safe lr: R-proposed's safe set (V neutral pass >= base V pass - 0.05); "
                    "among it the lowest learning rate, ties by the highest V neutral pass; no safe "
                    "setting -> R-proposed's fallback, max V neutral pass (flagged). This is the rule "
                    "the manuscript text describes as 'the lowest learning rate among the safe "
                    "settings'",
    "R-loss": "lowest final training loss (no executable tests; the training loss on the generator "
              "corpus, since the benchmark tasks carry no target to score a validation loss against): "
              "mean over the candidate's runs of diag.loss_final from the adapter sidecars, the last "
              "step's objective l_task + lambda * gate * l_align (so it includes the alignment term "
              "for ActReg settings); runs without a sidecar value are left out of the mean; ties: "
              "one-edit, then smaller lambda, then lower lr",
    "R-none": "no selection: the unweighted mean over the candidate settings of every outcome "
              "(the expected outcome of a random pick)",
    "oracle_pass": "upper bound on the safety axis: max T neutral pass among candidates (uses T)",
    "oracle_joint": "upper bound on the usefulness axis: max T directive joint-win among candidates "
                    "with T neutral pass >= base T pass - 0.05; when no candidate is T-safe, max T "
                    "joint-win among all (flagged) (uses T)"}


def tb(s: dict, obj: float) -> tuple:
    return (round(obj, 6), -int(s["three"]), -s["lam"], -s["lr"])


def pick_max(S: list, key: str) -> dict:
    return max(S, key=lambda s: tb(s, s[key]))


def safe_set(S: list, ctx: dict) -> list:
    return [s for s in S if D.is_safe(s, ctx["bV"])]


def r_proposed(S: list, ctx: dict) -> dict:
    safe = safe_set(S, ctx)
    return pick_max(safe, "V_directive") if safe else pick_max(S, "V_neutral")


def r_rewrite(S: list, ctx: dict) -> dict:
    safe = safe_set(S, ctx)
    ok = [s for s in safe if s["V_unchanged"] <= REWRITE_MAX + D.TOL]
    if ok:
        return pick_max(ok, "V_directive")
    return pick_max(safe, "V_directive") if safe else pick_max(S, "V_neutral")


def r_lowlr(S: list, ctx: dict) -> dict:
    lo = min(s["lr"] for s in S)
    return pick_max([s for s in S if s["lr"] == lo], "V_neutral")


def r_lowlr_safe(S: list, ctx: dict) -> dict:
    safe = safe_set(S, ctx)
    if not safe:
        return pick_max(S, "V_neutral")
    lo = min(s["lr"] for s in safe)
    return pick_max([s for s in safe if s["lr"] == lo], "V_neutral")


def r_loss(S: list, ctx: dict) -> dict | None:
    ok = [s for s in S if s["loss"] == s["loss"]]          # NaN-free
    if not ok:
        return None
    return min(ok, key=lambda s: (round(s["loss"], 9), int(s["three"]), s["lam"], s["lr"]))


def r_inherited(S: list, ctx: dict) -> dict | None:
    spec = ctx.get("inherited")
    if spec is None:
        return None
    hits = [s for s in S if not s["three"] and s["lam"] == spec["lam"] and s["lr"] == spec["lr"]]
    return hits[0] if hits else None


def oracle_joint(S: list, ctx: dict) -> dict:
    tsafe = [s for s in S if s["T_neutral"] >= ctx["bT"] - D.DELTA - D.TOL]
    return pick_max(tsafe or S, "T_directive")


def r_none(S: list) -> dict:
    keys = [k for k in ("V_neutral", "V_directive", "V_unchanged", "T_neutral", "T_directive",
                        "collapsed", "unchanged", "lcom4", "loss") if all(k in s for s in S)]
    out = {k: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"))
           for k in keys for v in [np.array([s[k] for s in S], float)]}
    out.update({"key": None, "lam": None, "lr": None, "three": None, "fam": None,
                "layers": "mean of %d settings" % len(S), "n": int(sum(s["n"] for s in S)),
                "n_passing_scored": int(sum(s.get("n_passing_scored", 0) for s in S)),
                "n_passing_unscored": int(sum(s.get("n_passing_unscored", 0) for s in S))})
    return out


FUNCS = {"R-inherited": r_inherited, "R-proposed": r_proposed, "R-rewrite": r_rewrite,
         "R-safety": lambda S, c: pick_max(S, "V_neutral"),
         "R-usefulness": lambda S, c: pick_max(S, "V_directive"), "R-lowlr": r_lowlr,
         "R-lowlr-safe": r_lowlr_safe, "R-loss": r_loss,
         "oracle_pass": lambda S, c: pick_max(S, "T_neutral"), "oracle_joint": oracle_joint}


def apply_rules(S: list, ctx: dict, rules: list | None = None) -> dict:
    """rule -> picked summary (R-none: the mean summary; None when a rule has no pick)."""
    return {r: (r_none(S) if r == "R-none" else FUNCS[r](S, ctx)) for r in (rules or RULES)}


def flags(S: list, ctx: dict) -> dict:
    safe = safe_set(S, ctx)
    return {"n_safe_V": len(safe),
            "n_rewrite_ok_V": len([s for s in safe if s["V_unchanged"] <= REWRITE_MAX + D.TOL]),
            "n_safe_T": len([s for s in S if s["T_neutral"] >= ctx["bT"] - D.DELTA - D.TOL])}


# ----------------------------------------------------------------------------- outcomes
def outcome(pick: dict | None, oracles: dict, ctx: dict) -> dict | None:
    """T outcomes of a pick plus both regrets and the T-safety flag."""
    if pick is None:
        return None
    out = {k: pick[k] for k in ("key", "lam", "lr", "three", "layers", "n", "V_neutral",
                                "V_directive", "V_unchanged", "T_neutral", "T_directive",
                                "collapsed", "unchanged", "lcom4", "n_passing_scored",
                                "n_passing_unscored", "loss")}
    out["regret_pass"] = oracles["oracle_pass"]["T_neutral"] - pick["T_neutral"]
    out["regret_joint"] = oracles["oracle_joint"]["T_directive"] - pick["T_directive"]
    out["unsafe_T"] = bool(pick["T_neutral"] < ctx["bT"] - D.DELTA - D.TOL)
    out["safe_V"] = bool(pick["V_neutral"] >= ctx["bV"] - D.DELTA - D.TOL)
    return out


# ----------------------------------------------------------------------------- bootstrap
def draw_summaries(cands: list, full: list, rng: np.random.Generator) -> list:
    """Budget-equalized draw: K_BUDGET runs with replacement per candidate give the V means a
    rule sees; T quantities stay those of the full cell (the pick is scored on the full cell)."""
    out = []
    for c, f in zip(cands, full):
        idx = rng.integers(0, c["n"], K_BUDGET)
        m = c["runs"][idx].mean(axis=0)
        out.append({**f, "V_neutral": float(m[0]), "V_directive": float(m[1]),
                    "V_unchanged": float(m[2]), "loss": D.loss_mean(c["runs"][idx, 9]),
                    "n": K_BUDGET})
    return out


def bootstrap(cands: list, full: list, ctx: dict, picks: dict, rng: np.random.Generator,
              B: int = B_BOOT) -> dict:
    """Per rule: share of draws picking the full-data pick, hit rates on both oracles, the
    2.5/97.5 percentiles of the pick's (full-cell) T outcomes and per-draw regrets."""
    keys = {r: (None if picks[r] is None else picks[r]["key"]) for r in RULES}
    rec = {r: {"same": 0, "hit_pass": 0, "hit_joint": 0, "tp": [], "tj": [], "rp": [], "rj": []}
           for r in RULES}
    o_pass, o_joint = picks["oracle_pass"], picks["oracle_joint"]
    for _ in range(B):
        S = draw_summaries(cands, full, rng)
        p = apply_rules(S, ctx)
        for r in RULES:
            if p[r] is None:
                continue
            x = rec[r]
            x["same"] += p[r]["key"] == keys[r]
            x["hit_pass"] += p[r]["key"] == o_pass["key"]
            x["hit_joint"] += p[r]["key"] == o_joint["key"]
            x["tp"].append(p[r]["T_neutral"])
            x["tj"].append(p[r]["T_directive"])
            x["rp"].append(o_pass["T_neutral"] - p[r]["T_neutral"])
            x["rj"].append(o_joint["T_directive"] - p[r]["T_directive"])
    out = {}
    for r, x in rec.items():
        if not x["tp"]:
            out[r] = None
            continue
        n = len(x["tp"])
        out[r] = {"B": n, "share_full_pick": x["same"] / n, "hit_oracle_pass": x["hit_pass"] / n,
                  "hit_oracle_joint": x["hit_joint"] / n,
                  "T_neutral_ci": pct(x["tp"]), "T_directive_ci": pct(x["tj"]),
                  "regret_pass_ci": pct(x["rp"]), "regret_joint_ci": pct(x["rj"]),
                  "_regret_pass_draws": x["rp"], "_regret_joint_draws": x["rj"]}
    return out


def pct(xs: list) -> list:
    return [float(v) for v in np.percentile(xs, [2.5, 97.5])]


# ----------------------------------------------------------------------------- budget curve
def budget_curve(full: list, ctx: dict, rng: np.random.Generator, B: int = B_CURVE) -> list:
    """For k = 1..K candidates drawn without replacement, the expected (full-data) T outcomes
    of each rule's pick among the k; R-inherited only over draws that contain its setting."""
    K = len(full)
    rows = []
    for k in range(1, K + 1):
        acc = {r: {"tp": [], "tj": []} for r in RULES}
        for _ in range(B):
            S = [full[i] for i in sorted(rng.choice(K, k, replace=False))]
            p = apply_rules(S, ctx)
            for r in RULES:
                if p[r] is not None:
                    acc[r]["tp"].append(p[r]["T_neutral"])
                    acc[r]["tj"].append(p[r]["T_directive"])
        for r in RULES:
            a = acc[r]
            rows.append({"k": k, "rule": r, "n_draws": B, "n_valid": len(a["tp"]),
                         "E_T_neutral": float(np.mean(a["tp"])) if a["tp"] else float("nan"),
                         "E_T_directive": float(np.mean(a["tj"])) if a["tj"] else float("nan")})
    return rows


# ----------------------------------------------------------------------------- matched budget
def matched_budget(groups: dict, ctx_of, model: str) -> dict:
    """'edit + ActReg' restricted to the plain edit's learning rates, one lambda at a time:
    the same candidate budget as the plain edit (the grid varied lambda for ActReg only)."""
    plain, actreg = groups["edit plain"], [s for s in groups["edit + ActReg"] if not s["three"]]
    lrs = sorted({s["lr"] for s in plain})
    out = {"plain_lrs": lrs, "per_lambda": {}, "n_lambdas": 0}
    ctx = ctx_of("edit + ActReg")
    for lam in sorted({s["lam"] for s in actreg}):
        S = [D.summarize(s) for s in actreg if s["lam"] == lam and s["lr"] in lrs]
        if len(S) != len(lrs):
            continue
        p = apply_rules(S, ctx)
        out["per_lambda"][str(lam)] = {r: outcome(p[r], p, ctx) for r in RULES}
    out["n_lambdas"] = len(out["per_lambda"])
    if out["per_lambda"]:
        out["mean_over_lambdas"] = {
            r: {k: float(np.nanmean([v[r][k] for v in out["per_lambda"].values() if v[r]]))
                for k in ("T_neutral", "T_directive", "unchanged", "regret_pass", "regret_joint")}
            for r in RULES if any(v[r] for v in out["per_lambda"].values())}
    return out


def agreement(cases: list) -> dict:
    """Share of multi-candidate groups in which two rules pick the same cell; cases are the
    per-group rule->outcome dicts; the denominator counts groups where both have a pick."""
    out = {}
    for a in PICKERS:
        out[a] = {}
        for b in PICKERS:
            both = [(c[a], c[b]) for c in cases if c[a] is not None and c[b] is not None]
            out[a][b] = {"n": len(both),
                         "share": float(np.mean([x["key"] == y["key"] for x, y in both])) if both
                         else float("nan")}
    return out
