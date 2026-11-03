"""Report of s6 (probe-ranked layer selection, runs_factors/DESIGN_s6.md, v2 frozen 2026-10-31):
curves top(k) / last(k) / random(k), Gap(k), Gap_last(k), k*, the hierarchical bootstrap (draws,
then seeds, then tasks, paired across arms) and predictions S6-1..S6-5 as frozen; both lrs
unselected as sensitivity; the probe_boot stability rule and the depth reading applied to the
wording. CPU only; writes `--out` (.json) and the .md beside it, refusing to overwrite either.

    python -m actreg2.s6_report --out ../runs_factors/s6_report.json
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
from . import probe_rank as PR

SEEDS = (700, 701)
B, BOOT_SEED = 10000, 20261103
FLOOR, KSTAR_TOL, S6_1_LINE, S6_3_BOUND, S6_5_MARGIN, JACCARD_NOISE, DEPTH_RHO = 0.05, 0.10, 0.10, 0.15, 0.10, 0.5, -0.8
TOP_KS = (0,) + J.S6_KS                   # k = 0 is the base model
RAND_KS = (0,) + J.S6_RANDOM_KS
OUTCOMES = (("directive", "joint"), ("neutral", "pass"), ("neutral", "joint"), ("directive", "copyex"))


# =========================================================================== layer sets
def layer_sets(model: str) -> dict:
    """{set name: layers} of the model's s6 cells (None = all layers)."""
    return {R.set_name(c): c.spec.lora_layers for c in J.cells("s6") if c.model == model}


def arm_sets(model: str) -> dict:
    """{'top1': [set], 'last1': [set], 'random1': [d0, d1, d2], 'all': [set]} by arm key."""
    out: dict = {}
    for name in layer_sets(model):
        tag = name.split(".")[2]
        if tag.startswith("rand"):
            out.setdefault("random" + tag[4:].split("d")[0], []).append(name)
        else:
            out.setdefault(tag, []).append(name)
    return {k: sorted(v) for k, v in out.items()}


def choose(model: str, mode, tab: dict) -> dict:
    """{set: {'lr', 'safe'}}: K's rule on V ('selected') or a fixed lr (unselected)."""
    out = {}
    for name in layer_sets(model):
        if mode == "selected":
            lr, safe = R.select(tab[name])
        else:
            lr, safe = mode, None
        out[name] = {"lr": lr, "safe": safe}
    return out


def cell_of(name: str, lr: float):
    return next(c for c in J.cells("s6") if R.set_name(c) == name and c.spec.lr == lr)


def arrays(model: str, lrs: dict, prompt: str, field: str) -> dict:
    """{arm key: (D, S, n) per-task values}, plus 'base': (1, 1, n)."""
    out = {k: np.stack([C.seed_matrix(cell_of(n, lrs[n]["lr"]), SEEDS, "T", prompt, field) for n in names])
           for k, names in arm_sets(model).items()}
    out["base"] = C.base_vec(model, "T", prompt, field)[None, None, :]
    return out


# =========================================================================== curves, bootstrap
def boot_arms(arrs: dict, b: int = B, seed: int = BOOT_SEED) -> dict:
    """{(model, arm): (b,) samples}. Tasks and seeds are resampled once per replicate and shared by
    every arm and model (paired); random draws are resampled per (model, k)."""
    rng = np.random.RandomState(seed)
    n = next(iter(next(iter(arrs.values())).values())).shape[2]
    w = S.task_weights(n, b, rng)
    sidx = rng.randint(0, len(SEEDS), size=(b, len(SEEDS)))
    out = {}
    for m in sorted(arrs):
        for k in sorted(arrs[m]):
            x = arrs[m][k]
            if k == "base":
                out[(m, k)] = w @ x[0, 0] / n
            else:
                didx = rng.randint(0, x.shape[0], size=(b, x.shape[0])) if k.startswith("random") else None
                out[(m, k)] = S.hier_arm(x, w, sidx, didx)
    return out


def curve(get, arm: str, ks) -> np.ndarray:
    """Stack top/random values over ks (k = 0 -> base) as (r, len(ks))."""
    return np.stack([np.atleast_1d(get("base" if k == 0 else "%s%d" % (arm, k))) for k in ks], axis=1)


def derived(get, model_arms) -> dict:
    """Gap, Gap_last, k* and the S6-1 differences from an accessor get(arm) -> values."""
    d = {"gap": {k: get("top%d" % k) - get("random%d" % k) for k in J.S6_RANDOM_KS},
         "gap_last": {k: get("top%d" % k) - get("last%d" % k) for k in J.S6_LAST_KS if "last%d" % k in model_arms},
         "all_minus_top1": get("all") - get("top1"), "all_minus_random1": get("all") - get("random1")}
    d["kstar_top"] = S.kstar(TOP_KS, curve(get, "top", TOP_KS), np.atleast_1d(get("all")), KSTAR_TOL)
    d["kstar_random"] = S.kstar(RAND_KS, curve(get, "random", RAND_KS), np.atleast_1d(get("all")), KSTAR_TOL)
    return d


def summ(point, samples) -> dict:
    lo, hi = S.interval(samples, 0.95)
    lo90, hi90 = S.interval(samples, 0.90)
    return {"value": float(np.atleast_1d(point)[0]), "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90}


def kstar_dist(point, samples) -> dict:
    vals, cnt = np.unique(samples, return_counts=True)
    p = float(np.atleast_1d(point)[0])
    return {"value": None if np.isinf(p) else p, "dist": {("all" if np.isinf(v) else "%g" % v): int(c) / len(samples)
                                                          for v, c in zip(vals, cnt)},
            "p_le_10": float(np.mean(samples <= 10))}


def analyse(mode, tab: dict) -> dict:
    """Curves, gaps, k* and the prediction quantities for one lr mode ('selected' or an lr)."""
    models = J.S6_MODELS
    lrs = {m: choose(m, mode, tab) for m in models}
    prim = {m: arrays(m, lrs[m], "directive", "joint") for m in models}
    pts = {m: {k: S.point_arm(x) for k, x in prim[m].items()} for m in models}
    bs = boot_arms(prim)
    out = {"lrs": {m: {n: v for n, v in lrs[m].items()} for m in models}, "per_model": {}}
    for m in models:
        dp = derived(lambda a, m=m: np.array([pts[m][a]]), prim[m])
        db = derived(lambda a, m=m: bs[(m, a)], prim[m])
        res = {"curves": {f"{pr}_{fd}": point_curves(m, lrs[m], pr, fd) for pr, fd in OUTCOMES},
               "gap": {k: summ(dp["gap"][k], db["gap"][k]) for k in dp["gap"]},
               "gap_last": {k: summ(dp["gap_last"][k], db["gap_last"][k]) for k in dp["gap_last"]},
               "all_minus_top1": summ(dp["all_minus_top1"], db["all_minus_top1"]),
               "all_minus_random1": summ(dp["all_minus_random1"], db["all_minus_random1"]),
               "kstar_top": kstar_dist(dp["kstar_top"], db["kstar_top"]),
               "kstar_random": kstar_dist(dp["kstar_random"], db["kstar_random"])}
        res["floor"] = {k: abs(pts[m]["top%d" % k] - pts[m]["base"]) <= FLOOR + 1e-12
                        and abs(pts[m]["random%d" % k] - pts[m]["base"]) <= FLOOR + 1e-12 for k in J.S6_RANDOM_KS}
        out["per_model"][m] = res
    pool = lambda get: np.mean([get(m, k) for m in models for k in (1, 3)], axis=0)  # noqa: E731
    out["pooled_gap_1_3"] = summ(pool(lambda m, k: pts[m]["top%d" % k] - pts[m]["random%d" % k]),
                                 pool(lambda m, k: bs[(m, "top%d" % k)] - bs[(m, "random%d" % k)]))
    return out


def point_curves(m: str, lrs: dict, prompt: str, field: str) -> dict:
    """Point estimate of every arm for one outcome; random arms also per draw."""
    arrs = arrays(m, lrs, prompt, field)
    out = {k: S.point_arm(x) for k, x in arrs.items()}
    for k, x in arrs.items():
        if k.startswith("random"):
            out[k + "_draws"] = [S.point_arm(x[d]) for d in range(x.shape[0])]
    return out


# =========================================================================== predictions, wording
def predictions(sel: dict) -> dict:
    P = sel["per_model"]
    models = list(P)
    s1 = {m: P[m]["all_minus_top1"]["value"] >= S6_1_LINE - 1e-12 and P[m]["all_minus_random1"]["value"] >= S6_1_LINE - 1e-12
          for m in models}
    g = sel["pooled_gap_1_3"]
    s3 = {m: -S6_3_BOUND <= P[m]["gap"][10]["lo90"] and P[m]["gap"][10]["hi90"] <= S6_3_BOUND for m in models}
    s4 = {m: P[m]["kstar_top"]["value"] is not None and P[m]["kstar_top"]["value"] <= 10 for m in models}
    s5 = {m: safety(P[m]["curves"]["neutral_pass"]) for m in models}
    return {"S6-1": {"per_model": s1, "verdict": "held" if all(s1.values()) else "not held"},
            "S6-2": {"pooled_gap": g, "verdict": S.three_way(g["lo"], g["hi"], 0.0)},
            "S6-3": {"per_model": s3, "verdict": "held" if all(s3.values()) else "not resolved"},
            "S6-4": {"per_model": s4, "verdict": "held" if all(s4.values()) else "not held"},
            "S6-5": {"per_model": s5, "verdict": "held" if all(not v["violations"] for v in s5.values()) else "not held"}}


def safety(c: dict) -> dict:
    """S6-5 on one model's T neutral pass curve: every arm-k >= base - 0.10."""
    line = c["base"] - S6_5_MARGIN
    arms = {k: v for k, v in c.items() if k != "base" and not k.endswith("_draws")}
    return {"line": line, "violations": {k: v for k, v in arms.items() if v < line - 1e-12},
            "draw_violations": {k: [round(x, 3) for x in v] for k, v in c.items()
                                if k.endswith("_draws") and min(v) < line - 1e-12}}


def wording(model: str) -> dict:
    """Depth reading and the probe_boot stability rule per k, plus each draw's overlap with top-k."""
    with open(os.path.join(PR.rank_dir(), "%s.json" % model), encoding="utf-8") as f:
        rho = json.load(f)["spearman_rank_vs_depth"]
    with open(os.path.join(PR.rank_dir(), "%s_boot.json" % model), encoding="utf-8") as f:
        boot = json.load(f)["by_k"]
    ls, n = layer_sets(model), J.N_LAYERS[model]
    out = {"spearman_rank_vs_depth": rho, "per_k": {}}
    for k in J.S6_KS:
        top = set(ls["s6.%s.top%d" % (model, k)])
        jac = boot[str(k)]["mean_jaccard"]
        equal_last = top == set(range(n - k, n))
        out["per_k"][k] = {"top_layers": sorted(top), "mean_jaccard": jac, "arbitrary": jac < JACCARD_NOISE,
                           "top_equals_last": equal_last, "depth_reading": rho <= DEPTH_RHO or equal_last,
                           "draw_overlap": [len(top & set(ls[d])) for d in sorted(ls) if ".rand%dd" % k in d]}
    out["gap_reads_as"] = "deepest-k vs random-k" if rho <= DEPTH_RHO else "probe-ranked vs random-k"
    return out


def third_seed_rule(sel: dict) -> dict:
    g = sel["pooled_gap_1_3"]
    fires = g["lo"] <= 0 <= g["hi"]
    present = [c.name for c in J.cells("s6") if c.level in ("top", "random") and c.spec.lora_layers
               and len(c.spec.lora_layers) in (1, 3) and C.seeds_present(c, (702,))]
    return {"fires": fires, "s6_contrast_cells_with_seed_702": present,
            "note": ("the rule fires but no seed-702 s6 contrast cell exists; reported on seeds 700-701"
                     if fires and not present else None)}


def evaluate() -> dict:
    tab = R.table("s6", SEEDS)
    sel = analyse("selected", tab)
    res = {"selected": sel, "unselected": {J.lr_s(lr): analyse(lr, tab) for lr in J.S6_LRS},
           "predictions": predictions(sel), "wording": {m: wording(m) for m in J.S6_MODELS},
           "third_seed": third_seed_rule(sel)}
    res["sensitivity_predictions"] = {k: predictions(v) for k, v in res["unselected"].items()}
    res["inputs"] = {"out_dir": R.out_dir(), "seeds": list(SEEDS), "b": B, "boot_seed": BOOT_SEED,
                     "actreg3_commit": C.actreg3_commit()}
    return res


def main(argv=None) -> int:
    from . import k_report_md as KM
    from . import s6_report_md as MD
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    md = os.path.splitext(a.out)[0] + ".md"
    for p in (a.out, md):
        if os.path.exists(p):
            raise SystemExit("REFUSING: %s exists" % p)
    res = evaluate()
    res["inputs"]["harness_commit"] = KM.commit()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    with open(md, "w", encoding="utf-8") as f:
        f.write(MD.markdown(res))
    for k, v in res["predictions"].items():
        print(k, v["verdict"])
    g = res["selected"]["pooled_gap_1_3"]
    print("pooled Gap(1,3) %.3f [%.3f, %.3f]" % (g["value"], g["lo"], g["hi"]), "third seed:", res["third_seed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
