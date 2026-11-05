"""Predictions K1-K8 of the configuration-factor studies (runs_factors/DESIGN.md, frozen
2026-10-31) evaluated as written, plus the secondary outcomes per cell (copy-excluded and strict
refactor, the directive 2x2). CPU only; writes `--out` (.json) and the .md beside it, refusing
to overwrite either.

    python -m actreg2.k_report --out ../runs_factors/k_report.json

Seeds 700, 701, and 702 only for the trainings K's third-seed rule commissioned
(runs_factors/third_seed/{s4,s5,fullft}_cells.json, and every cell sharing such a training):
`k_seeds`. A seed-702 cell that exists for another reason (s6's third seed reuses s5 trainings
by key, e.g. qwen3b F2@L25 = s5 F2@probe) is not part of K. diag has no third seed. Held / not held is decided on the point estimates, as the
predictions are written; the design states no interval for the K's, so each quantity carries a
95% percentile bootstrap over the 36 T tasks (B = 10000, seed 20261103), descriptive only.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import factors_jobs as J
from . import factors_report as R
from . import fx_cells as C
from . import fx_stats as S

BASE_SEEDS, THIRD_SEED = (700, 701), 702
DIAG_SEEDS = (700, 701)
RULE_STUDIES = ("s4", "s5", "fullft")
TOL = 0.10
K1_RISE = (3e-5, 5e-4)
K2_DIAGONAL = ((2e-3, 100), (1e-3, 200), (5e-4, 400), (2.5e-4, 800))
K8_HIGH_LRS = (3e-5, 1e-4)
EXCLUDED = ("fx__qwen1p5b__full@all__bs1__st200__lr0.0001__s702",)
_RULE_TRAINS: dict = {}


def third_seed_trains() -> frozenset:
    """Seed-702 training keys of the cells K's third-seed rule selected (third_seed/*_cells.json)."""
    root = R.out_dir()
    if root not in _RULE_TRAINS:
        keys = set()
        for study in RULE_STUDIES:
            with open(os.path.join(root, "third_seed", "%s_cells.json" % study), encoding="utf-8") as f:
                names = set(json.load(f))
            keys |= {J.FTrain(c.model, c.spec, THIRD_SEED).key for c in J.cells(study) if c.name in names}
        _RULE_TRAINS[root] = frozenset(keys)
    return _RULE_TRAINS[root]


def k_seeds(c) -> tuple:
    """The K design's seeds for one cell: 700, 701, plus 702 if the rule commissioned its training."""
    third = J.FTrain(c.model, c.spec, THIRD_SEED).key in third_seed_trains()
    return BASE_SEEDS + ((THIRD_SEED,) if third else ())


SEEDS = k_seeds


# =========================================================================== helpers
def cell_at(study: str, set_name: str, lr: float):
    for c in J.cells(study):
        if R.set_name(c) == set_name and (c.spec.lr if c.lr_ref is None else c.lr_ref) == lr:
            return c
    raise KeyError((study, set_name, lr))


def tv(c, prompt: str, field: str, part: str = "T", seeds=SEEDS, at=None) -> np.ndarray:
    return C.task_vec(c, seeds, part, prompt, field, at)


def ci(cols: dict, stat) -> dict:
    return S.boot(cols, stat)


def diff_ci(a: np.ndarray, b: np.ndarray) -> dict:
    return ci({"a": a, "b": b}, lambda m: m["a"] - m["b"])


def verdict(ok: bool) -> str:
    return "held" if ok else "not held"


def peak_interior(values) -> np.ndarray:
    """Per row: every position attaining the row maximum is strictly inside (not first/last)."""
    v = np.atleast_2d(np.asarray(values, dtype=float))
    at_max = v >= v.max(axis=1, keepdims=True) - 1e-12
    return ~(at_max[:, 0] | at_max[:, -1])


def lowest_meeting(lrs, values, line: float):
    """Lowest lr whose value >= line, None if none."""
    hit = [lr for lr, v in zip(lrs, values) if v >= line - 1e-12]
    return min(hit) if hit else None


def needs_higher(one, allv) -> bool:
    """K7(b): one-layer's lowest lr is higher than all-layer's, or it has none in the grid."""
    return one is None or (allv is not None and one > allv)


# =========================================================================== K1-K8
def k1_model(m: str) -> dict:
    cs = {lr: cell_at("s4", "s4.%s.F1" % m, lr) for lr in J.S4_F1_LRS}
    hi = [lr for lr in J.S4_F1_LRS if lr >= 1e-4]
    np_cols = {"p%d" % i: tv(cs[lr], "neutral", "pass") for i, lr in enumerate(hi)}
    sp = ci(np_cols, lambda d: S.spearman_rows(hi, np.stack([d["p%d" % i] for i in range(len(hi))], 1)))
    rise = diff_ci(tv(cs[K1_RISE[1]], "directive", "copyex"), tv(cs[K1_RISE[0]], "directive", "copyex"))
    j_cols = {"j%d" % i: tv(cs[lr], "directive", "joint") for i, lr in enumerate(J.S4_F1_LRS)}
    jm = np.array([j_cols["j%d" % i].mean() for i in range(len(J.S4_F1_LRS))])
    peak = [lr for lr, v in zip(J.S4_F1_LRS, jm) if v >= jm.max() - 1e-12]
    held = sp["value"] < 0 and rise["value"] > 0 and bool(peak_interior(jm)[0])
    return {"spearman_lr_neutral_pass_lr_ge_1e-4": sp, "copyex_rise_5e-4_minus_3e-5": rise,
            "t_directive_joint_by_lr": dict(zip(map(J.lr_s, J.S4_F1_LRS), jm.tolist())),
            "peak_lrs": peak, "p_boot_peak_interior": float(np.mean(inside_samples(j_cols, len(jm)))),
            "held_neutral_falls": sp["value"] < 0, "held_copyex_rises": rise["value"] > 0,
            "held_peak_inside": bool(peak_interior(jm)[0]), "held": held}


def inside_samples(j_cols: dict, c: int) -> np.ndarray:
    m = np.stack([j_cols["j%d" % i] for i in range(c)], 1)
    w = S.task_weights(m.shape[0], S.B_DEFAULT, np.random.RandomState(S.SEED_DEFAULT))
    return peak_interior(w @ m / m.shape[0])


def k1() -> dict:
    per = {m: k1_model(m) for m in J.S4_MODELS}
    n = sum(r["held"] for r in per.values())
    return {"per_model": per, "n_models_held": n, "held": n >= 3}


def diag_cell(m: str, lr: float):
    return next(c for c in J.cells("diag") if c.model == m and c.spec.lr == lr)


def edit_norm(c, at: int, seeds=DIAG_SEEDS) -> float:
    vals = []
    for s in seeds:
        p = os.path.join(R.out_dir(), c.model, "adapters", J.FTrain(c.model, c.spec, s).key + ".json")
        with open(p, encoding="utf-8") as f:
            vals.append(json.load(f)["diag"]["points"][str(at)]["edit_norm"])
    return float(np.mean(vals))


def range_ratio(d: dict, diag_keys, flat_keys) -> np.ndarray:
    a = np.stack([d[k] for k in diag_keys], 1)
    b = np.stack([d[k] for k in flat_keys], 1)
    ra, rb = a.max(1) - a.min(1), b.max(1) - b.min(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(rb > 0, ra / np.where(rb > 0, rb, 1.0), np.where(ra > 0, np.inf, np.nan))


def k2_model(m: str) -> dict:
    pts = [(lr, at) for lr in J.DIAG_LRS for at in J.DIAG_CKPTS]
    cols = {"%g@%d" % p: tv(diag_cell(m, p[0]), "neutral", "pass", seeds=DIAG_SEEDS, at=p[1]) for p in pts}
    dk = ["%g@%d" % p for p in K2_DIAGONAL]
    fk = ["%g@200" % lr for lr in J.DIAG_LRS]
    rr = ci(cols, lambda d: range_ratio(d, dk, fk))
    norms = [edit_norm(diag_cell(m, lr), at) for lr, at in pts]
    sp = ci(cols, lambda d: S.spearman_rows(norms, np.stack([d["%g@%d" % p] for p in pts], 1)))
    means = {k: float(v.mean()) for k, v in cols.items()}
    return {"neutral_t_pass": means, "edit_norm": dict(zip(cols, norms)),
            "range_diagonal": float(np.ptp([means[k] for k in dk])),
            "range_200_steps": float(np.ptp([means[k] for k in fk])), "range_ratio": rr,
            "spearman_edit_norm_neutral_pass": sp,
            "held_range": rr["value"] < 0.5, "held_norm": sp["value"] <= -0.6,
            "held": rr["value"] < 0.5 and sp["value"] <= -0.6}


def k2() -> dict:
    per = {m: k2_model(m) for m in J.S5_MODELS}
    held = all(r["held"] for r in per.values())
    return {"per_model": per, "held": held,
            "note": None if held else "K2 fails: per-step size matters (the design's stated consequence)"}


def s5_model_cells(m: str) -> list:
    return [c for c in J.cells("s5") if c.model == m]


def k3_model(m: str) -> dict:
    cs = s5_model_cells(m)
    groups = [R.set_name(c) for c in cs]
    cols = {c.name: tv(c, "neutral", "pass") for c in cs}

    def stat(d):
        v = np.stack([d[c.name] for c in cs], 1)
        w, b = S.eta_nested(v, groups)
        return w - b
    w, b = S.eta_nested(np.array([cols[c.name].mean() for c in cs]), groups)
    diff = ci(cols, stat)
    return {"eta2_lr_within_level": float(w[0]), "eta2_level": float(b[0]),
            "difference": diff, "n_cells": len(cs), "n_levels": len(set(groups)), "held": float(w[0]) > float(b[0])}


def k3() -> dict:
    per = {m: k3_model(m) for m in J.S5_MODELS}
    return {"per_model": per, "held": all(r["held"] for r in per.values())}


def k4() -> dict:
    tab = R.table("s5", SEEDS)
    rows, n_ok = {}, 0
    for name, r in tab.items():
        lrs = sorted(r)
        floor = R.base_rate(r[lrs[0]]["model"], "V", "neutral", "pass") - R.SAFE_MARGIN
        safe = [lr for lr in lrs if r[lr]["V_neutral_pass"] >= floor - 1e-12]
        best = max(r[lr]["T_neutral_pass"] for lr in lrs)
        if not safe:
            rows[name] = {"lowest_safe_lr": None, "best_t_neutral_pass": best, "within": False,
                          "note": "nothing safe: the rule selects nothing, counted as not within"}
            continue
        lo = min(safe)
        cols = {J.lr_s(lr): tv(cell_at("s5", name, lr), "neutral", "pass") for lr in lrs}
        gap = ci(cols, lambda d, lo=lo: np.max(np.stack(list(d.values()), 1), 1) - d[J.lr_s(lo)])
        ok = best - r[lo]["T_neutral_pass"] <= TOL + 1e-12
        n_ok += ok
        rows[name] = {"lowest_safe_lr": lo, "t_neutral_pass": r[lo]["T_neutral_pass"],
                      "best_t_neutral_pass": best, "best_minus_chosen": gap, "within": ok}
    share = n_ok / len(rows)
    n_safe = sum(v["lowest_safe_lr"] is not None for v in rows.values())
    return {"per_level": rows, "n_levels": len(rows), "n_within": n_ok, "share": share,
            "share_among_levels_with_a_safe_lr": n_ok / n_safe if n_safe else None, "held": share >= 0.8}


def sel_vec(sel: dict, name: str, study: str, prompt: str, field: str) -> np.ndarray:
    return tv(cell_at(study, name, sel[name]["lr"]), prompt, field)


def k5() -> dict:
    sel = R.selected("s5", SEEDS)
    per = {}
    for m in J.S5_MODELS:
        ref = sel_vec(sel, "s5.%s.ref" % m, "s5", "directive", "joint")
        d = {w: diff_ci(ref, sel_vec(sel, "s5.%s.F1@%s" % (m, w), "s5", "directive", "joint"))
             for w in ("probe-3", "probe+3")}
        special = all(v["value"] >= TOL - 1e-12 for v in d.values())
        per[m] = {"probe_minus": d, "selected_lrs": {k: sel["s5.%s.%s" % (m, k)]["lr"]
                                                     for k in ("ref", "F1@probe-3", "F1@probe+3")},
                  "held": not special}
    return {"per_model": per, "held": all(r["held"] for r in per.values())}


def k6() -> dict:
    sel = R.selected("s5", SEEDS)
    per = {}
    for m in J.S5_MODELS:
        out, ok = {}, True
        for b in J.S5_BATCH:
            for prompt, field in (("directive", "joint"), ("neutral", "pass")):
                d = diff_ci(sel_vec(sel, "s5.%s.bs%d" % (m, b), "s5", prompt, field),
                            sel_vec(sel, "s5.%s.ref" % m, "s5", prompt, field))
                out["bs%d_minus_bs1_%s_%s" % (b, prompt, field)] = d
                ok &= abs(d["value"]) <= TOL + 1e-12
        out["selected_lrs"] = {k: sel["s5.%s.%s" % (m, k)]["lr"] for k in ("ref", "bs4", "bs8")}
        per[m] = {**out, "held": ok}
    return {"per_model": per, "held": all(r["held"] for r in per.values())}


def lowest_lift(name: str, part: str) -> tuple:
    tab = R.table("s5", SEEDS)[name]
    lrs = sorted(tab)
    m = tab[lrs[0]]["model"]
    line = R.base_rate(m, part, "directive", "joint") + TOL
    vals = [tab[lr]["%s_directive_joint" % part] for lr in lrs]
    return lowest_meeting(lrs, vals, line), dict(zip(map(J.lr_s, lrs), vals)), line


def k7() -> dict:
    sel = R.selected("s5", SEEDS)
    per = {}
    for m in J.S5_MODELS:
        alln = sel_vec(sel, "s5.%s.F2@all" % m, "s5", "neutral", "pass")
        a_lo, a_vals, line = lowest_lift("s5.%s.F2@all" % m, "T")
        av_lo = lowest_lift("s5.%s.F2@all" % m, "V")[0]
        out, ok = {"all_layer_lowest_lift_lr_T": a_lo, "all_layer_T_directive_joint": a_vals,
                   "lift_line_T": line}, True
        for w in ("probe", "last"):
            name = "s5.%s.F2@%s" % (m, w)
            d = diff_ci(sel_vec(sel, name, "s5", "neutral", "pass"), alln)
            lo, vals, _ = lowest_lift(name, "T")
            a, b = abs(d["value"]) <= TOL + 1e-12, needs_higher(lo, a_lo)
            out[w] = {"t_neutral_pass_minus_all": d, "selected_lr": sel[name]["lr"],
                      "lowest_lift_lr_T": lo, "T_directive_joint": vals, "held_a": a, "held_b": b,
                      "sensitivity_V": {"lowest_lift_lr_V": lowest_lift(name, "V")[0],
                                        "all_layer_V": av_lo,
                                        "held_b": needs_higher(lowest_lift(name, "V")[0], av_lo)}}
            ok &= a and b
        per[m] = {**out, "held": ok}
    return {"per_model": per, "held": all(r["held"] for r in per.values())}


def k8() -> dict:
    sel = R.selected("fullft", SEEDS)
    m = J.FULL_MODEL
    full = sel_vec(sel, "fullft.%s.full" % m, "fullft", "directive", "joint")
    beats = {k: diff_ci(full, sel_vec(sel, "fullft.%s.%s" % (m, k), "fullft", "directive", "joint"))
             for k in ("F1", "F2")}
    a = all(v["value"] < TOL - 1e-12 for v in beats.values())
    base = C.base_vec(m, "T", "neutral", "pass")
    drops = {}
    for lr in K8_HIGH_LRS:
        c = cell_at("fullft", "fullft.%s.full" % m, lr)
        drops[J.lr_s(lr)] = {**diff_ci(base, tv(c, "neutral", "pass")), "seeds": C.seeds_present(c, SEEDS)}
    b = all(v["value"] >= 0.15 - 1e-12 for v in drops.values())
    return {"full_minus": beats, "selected": {k: {"lr": sel["fullft.%s.%s" % (m, k)]["lr"],
                                                  "safe": sel["fullft.%s.%s" % (m, k)]["safe"]}
                                              for k in ("full", "F1", "F2")},
            "base_t_neutral_pass": float(base.mean()), "neutral_drop_at_lr": drops,
            "held_a": a, "held_b": b, "held": a and b}


# =========================================================================== secondary, missing
def secondary_table() -> dict:
    out = {}
    for study in ("s4", "s5", "fullft"):
        for c in J.cells(study):
            out[c.name] = C.secondary(c, SEEDS)
    for c in J.cells("diag"):
        for at in J.DIAG_CKPTS:
            out["%s@%d" % (c.name, at)] = {f: float(C.task_vec(c, DIAG_SEEDS, "T", "directive", f, at).mean())
                                           for f in C.BASE_FIELDS + C.CLASSIFIER_FIELDS}
    return out


def missing_third_seed() -> list:
    """Third-seed cells (runs_factors/third_seed/*_cells.json) whose seed-702 cell is absent."""
    out = []
    for study in ("s4", "s5", "fullft"):
        with open(os.path.join(R.out_dir(), "third_seed", "%s_cells.json" % study), encoding="utf-8") as f:
            names = set(json.load(f))
        for c in J.cells(study):
            if c.name in names and 702 not in C.seeds_present(c, (702,)):
                out.append({"study": study, "cell": c.name, "train_key": J.FTrain(c.model, c.spec, 702).key,
                            "excluded_by_design": J.FTrain(c.model, c.spec, 702).key in EXCLUDED})
    return out


def evaluate() -> dict:
    res = {"k%d" % i: f() for i, f in enumerate((k1, k2, k3, k4, k5, k6, k7, k8), 1)}
    res["held"] = {k: v["held"] for k, v in res.items()}
    res["secondary"] = secondary_table()
    res["missing_third_seed"] = missing_third_seed()
    res["inputs"] = {"out_dir": R.out_dir(), "seeds": list(BASE_SEEDS + (THIRD_SEED,)),
                     "diag_seeds": list(DIAG_SEEDS),
                     "bootstrap": {"b": S.B_DEFAULT, "seed": S.SEED_DEFAULT, "level": 0.95,
                                   "kind": "percentile, over the 36 T tasks, paired across cells"},
                     "classifiers": C.CLASSIFIERS}
    return res


def main(argv=None) -> int:
    from . import k_report_md as MD
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    md = os.path.splitext(a.out)[0] + ".md"
    for p in (a.out, md):
        if os.path.exists(p):
            raise SystemExit("REFUSING: %s exists" % p)
    res = evaluate()
    res["inputs"]["harness_commit"] = MD.commit()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    with open(md, "w", encoding="utf-8") as f:
        f.write(MD.markdown(res))
    for k, v in res["held"].items():
        print(k.upper(), verdict(v))
    print("missing third-seed cells:", [m["cell"] for m in res["missing_third_seed"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
