"""S6-2 on three seeds (DESIGN_s6.md, third-seed rule): the rule fired after seeds 700-701
(s6_report.json, pooled Gap(1,3) CI straddles 0), seed 702 was run for the contrast cells
(top and random at k in {1, 3}, both models, both lrs). This recomputes the pooled Gap(1,3)
with K's lr rule on V over seeds 700-702 and the same hierarchical bootstrap (draws, seeds,
tasks; paired). Other predictions stay on seeds 700-701. CPU only; refuses to overwrite.

    python -m actreg2.s6_third --out ../runs_factors/s6_third_seed.json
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
from . import s6_report as SR

SEEDS3 = (700, 701, 702)
ARMS = ("top1", "top3", "random1", "random3")


def contrast_arrays(model: str, tab: dict) -> tuple:
    """{arm: (D, 3, n)} T directive joint at each set's V-selected lr, and the chosen lrs."""
    sets = SR.arm_sets(model)
    lrs = {n: R.select(tab[n]) for a in ARMS for n in sets[a]}
    arr = {a: np.stack([C.seed_matrix(SR.cell_of(n, lrs[n][0]), SEEDS3, "T", "directive", "joint")
                        for n in sets[a]]) for a in ARMS}
    return arr, {n: {"lr": lr, "safe": safe} for n, (lr, safe) in lrs.items()}


def pooled_gap(arrs: dict, b: int = SR.B, seed: int = SR.BOOT_SEED) -> dict:
    rng = np.random.RandomState(seed)
    n = arrs[J.S6_MODELS[0]]["top1"].shape[2]
    w = S.task_weights(n, b, rng)
    sidx = rng.randint(0, len(SEEDS3), size=(b, len(SEEDS3)))
    bs, pts = {}, {}
    for m in sorted(arrs):
        for a in ARMS:
            x = arrs[m][a]
            didx = rng.randint(0, x.shape[0], size=(b, x.shape[0])) if a.startswith("random") else None
            bs[(m, a)] = S.hier_arm(x, w, sidx, didx)
            pts[(m, a)] = S.point_arm(x)
    pool = lambda d: np.mean([d[(m, "top%d" % k)] - d[(m, "random%d" % k)]  # noqa: E731
                              for m in J.S6_MODELS for k in (1, 3)], axis=0)
    g = SR.summ(pool(pts), pool(bs))
    per = {m: {k: pts[(m, "top%d" % k)] - pts[(m, "random%d" % k)] for k in (1, 3)} for m in J.S6_MODELS}
    return {"pooled_gap_1_3": g, "per_model_gap": per, "verdict": S.three_way(g["lo"], g["hi"], 0.0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit("REFUSING: %s exists" % a.out)
    tab = R.table("s6", SEEDS3)
    arrs, lrs = {}, {}
    for m in J.S6_MODELS:
        arrs[m], lrs[m] = contrast_arrays(m, tab)
    missing = {m: [x for x, v in arrs[m].items() if np.isnan(v).all(axis=2).any()] for m in arrs}
    res = {"seeds": list(SEEDS3), "lrs": lrs, "missing_seed_rows": missing, **pooled_gap(arrs)}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    g = res["pooled_gap_1_3"]
    print("S6-2 (3 seeds) pooled Gap(1,3) %.3f [%.3f, %.3f] -> %s" % (g["value"], g["lo"], g["hi"], res["verdict"]))
    print("per model", {m: {k: round(v, 3) for k, v in d.items()} for m, d in res["per_model_gap"].items()})
    print("missing", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
