"""Sensitivity of the rule comparison to the validation/test split (concern K4c).

The primary split is V = the first 30 benchmark tasks (all 'easy' in the task file) and
T = the other 36 (6 easy, 15 medium, 15 hard). Every stored run scored all 66 tasks, so
the same candidates can be re-selected under another split without a GPU:
  swapped  V' = the primary T (36 tasks), T' = the primary V (30 easy tasks);
  hardV    V' = the 15 medium tasks + HARDV_N_EASY of the 36 easy tasks drawn once with
           numpy default_rng(HARDV_SEED) (without replacement), T' = the other easy tasks
           + the 15 hard tasks.
Under a variant everything a rule sees is recomputed from V' (base V' pass, safe set,
escalation); candidate sets (MIN_RUNS, both prompts) do not depend on the split. No
bootstrap or budget curve: these are sensitivity analyses on the picks. The primary split
stays the analysis of record.

The per-difficulty table gives, per candidate of the primary groups, the neutral pass rate
on V (30 easy), on the 6 easy, 15 medium and 15 hard tasks of T, so that 'does the easy V
predict hard-task loss' is read directly; per rule the hard-task regret (max T-hard pass
among the candidates minus the pick's) and the groups where the pick is safe on V but
loses more than DELTA against the base on the hard tasks.
"""
from __future__ import annotations

import numpy as np

import rule_compare_data as D
import rule_compare_rules as R
import select_config as sc

HARDV_SEED = 0
HARDV_N_EASY = 18
PARTS = {"V_easy30": "neutral pass on V (tasks 1-30, easy)", "T_easy": "T, easy (tasks 31-36)",
         "T_medium": "T, medium (tasks 37-51)", "T_hard": "T, hard (tasks 52-66)"}
KEEP = ("key", "lam", "lr", "three", "layers", "n", "V_neutral", "V_directive", "T_neutral",
        "T_directive", "collapsed", "unchanged")


# ----------------------------------------------------------------------------- splits
def splits(difficulty: list) -> dict:
    """name -> {'V': indices, 'T': indices, 'note'} for the primary and the two variants."""
    easy = [i for i, d in enumerate(difficulty) if d == "easy"]
    medium = [i for i, d in enumerate(difficulty) if d == "medium"]
    hard = [i for i, d in enumerate(difficulty) if d == "hard"]
    v0, t0 = D.PRIMARY_SPLIT
    rng = np.random.default_rng(HARDV_SEED)
    easy_v = sorted(int(i) for i in rng.choice(easy, HARDV_N_EASY, replace=False))
    hv = sorted(medium + easy_v)
    out = {"primary": {"V": v0, "T": t0, "note": "V: tasks 1-30 (all easy); T: tasks 31-66"},
           "swapped": {"V": t0, "T": v0, "note": "V': the primary T (36 tasks); T': the primary V"},
           "hardV": {"V": hv, "T": [i for i in range(66) if i not in hv],
                     "note": "V': 15 medium + %d easy drawn with seed %d; T': the other %d easy + 15 "
                             "hard" % (HARDV_N_EASY, HARDV_SEED, len(easy) - HARDV_N_EASY)}}
    for sp in out.values():
        sp["composition"] = {part: {d: sum(difficulty[i] == d for i in sp[part]) for d in ("easy", "medium", "hard")}
                             for part in ("V", "T")}
    return out


def parts(difficulty: list) -> dict:
    v0, t0 = D.PRIMARY_SPLIT
    return {"V_easy30": v0, "T_easy": [i for i in t0 if difficulty[i] == "easy"],
            "T_medium": [i for i in t0 if difficulty[i] == "medium"],
            "T_hard": [i for i in t0 if difficulty[i] == "hard"]}


# ----------------------------------------------------------------------------- one split
def run_split(full_cells: dict, full_base: dict, split: dict, models: list) -> dict:
    """Picks and T outcomes of every rule per group under one split (no bootstrap)."""
    cells, base = D.apply_split(full_cells, full_base, (split["V"], split["T"]))
    out = {}
    for m in models:
        bs = D.base_scores(base, m)
        groups = D.settings_by_group(m, cells, base)
        spec = D.inherited_spec(m, groups)
        out[m] = {"base": bs, "groups": {}}
        for name, approach, cands, kind in D.analysis_groups(groups, bs["V_pass"]):
            full = [D.summarize(c) for c in cands]
            ctx = {"bV": bs["V_pass"], "bT": bs["T_pass"], "inherited": spec.get(approach)}
            picks = R.apply_rules(full, ctx)
            out[m]["groups"][name] = {
                "kind": kind, "approach": approach, "n_candidates": len(cands),
                "flags": R.flags(full, ctx),
                "candidates": [{k: s[k] for k in KEEP} for s in full],
                "rules": {r: R.outcome(picks[r], picks, ctx) for r in R.RULES}}
    return out


def part_pass(full_cells: dict, full_base: dict, idx: list, models: list) -> dict:
    """model -> {'base': pass, candidate key (tuple) -> mean neutral pass} on the tasks idx."""
    cells, base = D.apply_split(full_cells, full_base, (idx, idx))
    out = {}
    for m in models:
        bs = D.base_scores(base, m)
        groups = D.settings_by_group(m, cells, base)
        rec = {"base": bs["V_pass"]}
        for g in groups.values():
            for s in g:
                rec[tuple(s["key"])] = D.summarize(s)["V_neutral"]
        out[m] = rec
    return out


# ----------------------------------------------------------------------------- comparison
def multi(res: dict) -> list:
    return [(m, n) for m, mres in res.items() for n, g in mres["groups"].items() if g["n_candidates"] > 1]


def pick_of(g: dict, r: str) -> tuple | None:
    x = g["rules"][r]
    return None if x is None or x["key"] is None else tuple(x["key"])


def compare(primary: dict, variant: dict) -> dict:
    """Per rule (kind 'group' only, as the cross-model summary): groups compared, picks
    changed, mean T' outcomes; the changed picks (every kind) with their outcome on the
    primary T (both picks) and on the variant T' (variant pick)."""
    common = [(m, n) for m, n in multi(primary) if n in variant[m]["groups"]]
    out = {"n_groups_common": len(common), "groups_only_in_primary": [
        "%s / %s" % (m, n) for m, n in multi(primary) if n not in variant[m]["groups"]],
           "groups_only_in_variant": ["%s / %s" % (m, n) for m, n in multi(variant)
                                      if n not in primary[m]["groups"]], "rules": {}, "changes": []}
    for r in R.PICKERS:
        rows = [(m, n) for m, n in common if primary[m]["groups"][n]["rules"][r] is not None
                and variant[m]["groups"][n]["rules"][r] is not None and primary[m]["groups"][n]["kind"] == "group"]
        vx = [variant[m]["groups"][n]["rules"][r] for m, n in rows]
        changed = [(m, n) for m, n in common if primary[m]["groups"][n]["rules"][r] is not None
                   and variant[m]["groups"][n]["rules"][r] is not None
                   and pick_of(primary[m]["groups"][n], r) != pick_of(variant[m]["groups"][n], r)]
        out["rules"][r] = {"n_groups": len(rows), "n_changed": sum(primary[m]["groups"][n]["kind"] == "group" for m, n in changed),
                           "n_changed_incl_escalated": len(changed),
                           "mean_T_neutral": float(np.mean([x["T_neutral"] for x in vx])),
                           "mean_T_directive": float(np.mean([x["T_directive"] for x in vx])),
                           "mean_regret_pass": float(np.mean([x["regret_pass"] for x in vx])),
                           "mean_regret_joint": float(np.mean([x["regret_joint"] for x in vx])),
                           "unsafe_T": int(sum(x["unsafe_T"] for x in vx))}
        for m, n in changed:
            pg, vg = primary[m]["groups"][n], variant[m]["groups"][n]
            vkey = pick_of(vg, r)
            on_primary = next(c for c in pg["candidates"] if tuple(c["key"]) == vkey)
            out["changes"].append({
                "model": m, "group": n, "kind": pg["kind"], "rule": r,
                "primary_pick": _setting(pg["rules"][r]), "variant_pick": _setting(vg["rules"][r]),
                "primary_pick_T": _t(pg["rules"][r]),
                "variant_pick_on_primary_T": _t(on_primary, primary[m]["base"]["T_pass"]),
                "variant_pick_on_variant_T": _t(vg["rules"][r]),
                "variant_n_safe_V": vg["flags"]["n_safe_V"], "primary_n_safe_V": pg["flags"]["n_safe_V"]})
    return out


def _setting(x: dict) -> dict:
    return {"lr": x["lr"], "lam": x["lam"], "layers": x["layers"]}


def _t(x: dict, bT: float | None = None) -> dict:
    unsafe = x["unsafe_T"] if bT is None else x["T_neutral"] < bT - D.DELTA - D.TOL
    return {"T_neutral": x["T_neutral"], "T_directive": x["T_directive"], "unsafe_T": bool(unsafe)}


# ----------------------------------------------------------------------------- difficulty
def difficulty_table(primary: dict, passes: dict) -> dict:
    """Per primary multi-candidate group: every candidate's pass per part, the V-safe and
    hard-safe sets, and per rule the pick's T-hard pass and hard regret."""
    out = {"groups": {}, "rules": {}}
    acc = {r: {"hard_regret": [], "v_safe_hard_unsafe": 0, "n": 0} for r in R.PICKERS}
    for m, n in multi(primary):
        g, bs = primary[m]["groups"][n], primary[m]["base"]
        b_hard = passes["T_hard"][m]["base"]
        rows = []
        for c in g["candidates"]:
            k = tuple(c["key"])
            row = {"lr": c["lr"], "lam": c["lam"], "layers": c["layers"],
                   **{p: passes[p][m][k] for p in PARTS}}
            row["safe_V"] = bool(row["V_easy30"] >= bs["V_pass"] - D.DELTA - D.TOL)
            row["safe_hard"] = bool(row["T_hard"] >= b_hard - D.DELTA - D.TOL)
            rows.append(row)
        best_hard = max(r["T_hard"] for r in rows)
        order_v = sorted(range(len(rows)), key=lambda i: -rows[i]["V_easy30"])
        order_h = sorted(range(len(rows)), key=lambda i: -rows[i]["T_hard"])
        rec = {"base": {p: passes[p][m]["base"] for p in PARTS}, "candidates": rows,
               "n_safe_V": sum(r["safe_V"] for r in rows), "n_safe_hard": sum(r["safe_hard"] for r in rows),
               "top_V_is_top_hard": bool(rows[order_v[0]]["T_hard"] >= best_hard - D.TOL),
               "spearman_V_hard": _spearman([r["V_easy30"] for r in rows], [r["T_hard"] for r in rows]),
               "rules": {}}
        for r in R.PICKERS:
            x = g["rules"][r]
            if x is None:
                continue
            i = next(i for i, c in enumerate(g["candidates"]) if tuple(c["key"]) == tuple(x["key"]))
            hr = best_hard - rows[i]["T_hard"]
            flag = rows[i]["safe_V"] and not rows[i]["safe_hard"]
            rec["rules"][r] = {"T_hard": rows[i]["T_hard"], "hard_regret": hr, "safe_V": rows[i]["safe_V"],
                               "safe_hard": rows[i]["safe_hard"], "V_safe_but_hard_unsafe": bool(flag)}
            acc[r]["hard_regret"].append(hr)
            acc[r]["v_safe_hard_unsafe"] += int(flag)
            acc[r]["n"] += 1
        out["groups"]["%s / %s" % (m, n)] = rec
    for r, a in acc.items():
        out["rules"][r] = {"n_groups": a["n"], "mean_hard_regret": float(np.mean(a["hard_regret"])),
                           "n_V_safe_but_hard_unsafe": a["v_safe_hard_unsafe"]}
    return out


def _spearman(a: list, b: list):
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(v: list) -> np.ndarray:
    v = np.asarray(v, float)
    order = v.argsort()
    r = np.empty(len(v), float)
    r[order] = np.arange(len(v))
    for val in np.unique(v):              # average ranks on ties
        idx = np.where(v == val)[0]
        r[idx] = r[idx].mean()
    return r


# ----------------------------------------------------------------------------- driver
def analyse(models: list | None = None, full: tuple | None = None) -> dict:
    models = models or sc.MODELS
    full_cells, full_base = full if full is not None else D.load_full(models)[:2]
    diff = D.task_difficulty()
    sp = splits(diff)
    runs = {name: run_split(full_cells, full_base, s, models) for name, s in sp.items()}
    passes = {p: part_pass(full_cells, full_base, idx, models) for p, idx in parts(diff).items()}
    return {"splits": {n: {k: v for k, v in s.items()} for n, s in sp.items()},
            "hardv_seed": HARDV_SEED, "hardv_n_easy": HARDV_N_EASY,
            "difficulty_counts": {d: diff.count(d) for d in ("easy", "medium", "hard")},
            "runs": runs, "compare": {n: compare(runs["primary"], runs[n]) for n in ("swapped", "hardV")},
            "difficulty": difficulty_table(runs["primary"], passes)}


# ----------------------------------------------------------------------------- output
def f3(x) -> str:
    return "--" if x is None else "%.3f" % x


def _st(x: dict) -> str:
    return "lr %g, lam %g, L %s" % (x["lr"], x["lam"], x["layers"])


def md_compare(name: str, sp: dict, c: dict) -> list:
    L = ["### %s: %s (V' %s; T' %s); %d groups in common%s" % (
        name, sp["note"], sp["composition"]["V"], sp["composition"]["T"], c["n_groups_common"],
        "; only in primary: %s" % c["groups_only_in_primary"] if c["groups_only_in_primary"] else ""), "",
         "| rule | groups | picks changed (incl. escalated) | unsafe on T' | mean T' pass | mean T' joint | mean regret pass (T') | mean regret joint (T') |",
         "|---|---|---|---|---|---|---|---|"]
    for r, v in c["rules"].items():
        L.append("| %s | %d | %d (%d) | %d | %s | %s | %s | %s |" % (
            r, v["n_groups"], v["n_changed"], v["n_changed_incl_escalated"], v["unsafe_T"], f3(v["mean_T_neutral"]),
            f3(v["mean_T_directive"]), f3(v["mean_regret_pass"]), f3(v["mean_regret_joint"])))
    L += ["", "| model | group | rule | primary pick | variant pick | safe on V / V' | primary pick on T: pass, joint | variant pick on T: pass, joint | variant pick on T': pass, joint |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ch in c["changes"]:
        a, b, d = ch["primary_pick_T"], ch["variant_pick_on_primary_T"], ch["variant_pick_on_variant_T"]
        L.append("| %s | %s | %s | %s | %s | %d / %d | %s, %s | %s, %s | %s, %s |" % (
            ch["model"], ch["group"], ch["rule"], _st(ch["primary_pick"]), _st(ch["variant_pick"]),
            ch["primary_n_safe_V"], ch["variant_n_safe_V"], f3(a["T_neutral"]), f3(a["T_directive"]),
            f3(b["T_neutral"]), f3(b["T_directive"]), f3(d["T_neutral"]), f3(d["T_directive"])))
    return L + [""]


def md_difficulty(d: dict) -> list:
    L = ["### Per candidate: V pass (30 easy) against pass on the easy, medium and hard tasks of T", "",
         "Per group: the candidates' neutral pass on V and on each difficulty part of T; safe on V (>= base V pass "
         "- 0.05) and 'safe on hard' (T-hard pass >= base T-hard pass - 0.05). Per rule: the pick's T-hard pass, "
         "hard regret (max T-hard among the candidates minus the pick's) and whether the pick is safe on V but "
         "not on the hard tasks (a loss the easy V did not show).", "",
         "| rule | groups | mean hard regret | picks safe on V but unsafe on hard |", "|---|---|---|---|"]
    L += ["| %s | %d | %s | %d |" % (r, v["n_groups"], f3(v["mean_hard_regret"]), v["n_V_safe_but_hard_unsafe"])
          for r, v in d["rules"].items()]
    L.append("")
    for name, g in d["groups"].items():
        L += ["#### %s: base %s; safe on V %d, safe on hard %d; top-V candidate is top on hard: %s; Spearman(V, hard) %s" % (
            name, ", ".join("%s %.3f" % (p, g["base"][p]) for p in PARTS), g["n_safe_V"], g["n_safe_hard"],
            "yes" if g["top_V_is_top_hard"] else "no", f3(g["spearman_V_hard"])), "",
              "| candidate | V pass | T easy | T medium | T hard | safe V | safe hard |", "|---|---|---|---|---|---|---|"]
        L += ["| %s | %s | %s | %s | %s | %s | %s |" % (_st(c), f3(c["V_easy30"]), f3(c["T_easy"]), f3(c["T_medium"]),
                                                        f3(c["T_hard"]), "yes" if c["safe_V"] else "no",
                                                        "yes" if c["safe_hard"] else "no") for c in g["candidates"]]
        L += ["", "| rule | pick T hard | hard regret | safe V | safe hard |", "|---|---|---|---|---|"]
        L += ["| %s | %s | %s | %s | %s |" % (r, f3(x["T_hard"]), f3(x["hard_regret"]), "yes" if x["safe_V"] else "no",
                                               "yes" if x["safe_hard"] else "no") for r, x in g["rules"].items()]
        L.append("")
    return L


def md_section(sp: dict) -> list:
    L = ["## Sensitivity to the validation/test split (K4c)", "",
         "Task difficulty in the task file: %s. The primary split (%s) is the analysis of record; the variants "
         "re-select the same candidates from a different V (base V' pass, safe set and escalation recomputed on "
         "V'), without bootstrap or budget curve. 'Picks changed' counts the multi-candidate groups of kind 'group' "
         "(the 10 of the cross-model summary; escalated groups in parentheses). The primary-T outcome of a "
         "variant pick is read from the same candidate's stored T cells." % (
             sp["difficulty_counts"], sp["splits"]["primary"]["note"]), ""]
    for name in ("swapped", "hardV"):
        L += md_compare(name, sp["splits"][name], sp["compare"][name])
    return L + md_difficulty(sp["difficulty"])


def write_tex(sp: dict, path: str, comment: str, rule_tex: dict) -> None:
    L = [comment + "%% Columns: rule & swapped split: picks changed of n, unsafe on T', mean T' pass, regret pass & "
         "hard-V split: the same & primary split: mean hard-task regret, picks safe on V but not on the hard tasks."]
    for r in sp["compare"]["swapped"]["rules"]:
        a, b = sp["compare"]["swapped"]["rules"][r], sp["compare"]["hardV"]["rules"][r]
        h = sp["difficulty"]["rules"][r]
        L.append("%s & %d of %d & %d & %.2f & %.2f & %d of %d & %d & %.2f & %.2f & %.2f & %d \\\\" % (
            rule_tex[r], a["n_changed"], a["n_groups"], a["unsafe_T"], a["mean_T_neutral"], a["mean_regret_pass"],
            b["n_changed"], b["n_groups"], b["unsafe_T"], b["mean_T_neutral"], b["mean_regret_pass"],
            h["mean_hard_regret"], h["n_V_safe_but_hard_unsafe"]))
    L.append(r"\bottomrule")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
