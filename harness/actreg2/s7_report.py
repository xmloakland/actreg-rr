"""Report of s7 (single-layer sweep, runs_factors/DESIGN_s7.md): per-layer probe measures against
T outcomes, predictions S7-1..S7-4 evaluated as frozen. CPU only; writes `--out` (refuses to
overwrite).

    python -m actreg2.s7_report --out ../runs_factors/s7_report.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import factors_jobs as J
from . import factors_report as R
from . import probe_rank as PR

SEED, N_PERM, PERM_SEED = 700, 10000, 20261102


def _rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                       # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b) -> float:
    return float(np.corrcoef(_rankdata(a), _rankdata(b))[0, 1])


def perm_p(a, b, n: int = N_PERM, seed: int = PERM_SEED) -> float:
    """Two-sided permutation p of Spearman(a, b)."""
    rng = np.random.RandomState(seed)
    obs = abs(spearman(a, b))
    ra, rb = _rankdata(a), _rankdata(b)
    hits = sum(abs(np.corrcoef(ra, rng.permutation(rb))[0, 1]) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def partial_spearman(a, b, z) -> float:
    """Spearman of a and b with z partialled out (on ranks)."""
    ra, rb, rz = _rankdata(a), _rankdata(b), _rankdata(z)
    def resid(r):
        beta = np.polyfit(rz, r, 1)
        return r - np.polyval(beta, rz)
    return float(np.corrcoef(resid(ra), resid(rb))[0, 1])


def layers(model: str) -> dict:
    with open(os.path.join(PR.rank_dir(), "%s.json" % model), encoding="utf-8") as f:
        pl = json.load(f)["per_layer"]
    n = J.N_LAYERS[model]
    cells = {c.spec.lora_layers[0]: c for c in J.cells("s7") if c.model == model}
    base_np = R.base_rate(model, "T", "neutral", "pass")
    rows = []
    for d in range(n):
        c = cells[d]
        c2_prev = pl[str(d - 1)]["c2_auc"] if d > 0 else 0.5
        npass = R.cell_rate(c, SEED, "T", "neutral", "pass")
        rows.append({"layer": d, "auc": pl[str(d)]["c0_auc"], "c2": pl[str(d)]["c2_auc"],
                     "c2_gain": pl[str(d)]["c2_auc"] - c2_prev, "depth": d / (n - 1),
                     "t_neutral_pass": npass, "harm": base_np - npass,
                     "t_directive_joint": R.cell_rate(c, SEED, "T", "directive", "joint")})
    return {"base_t_neutral_pass": base_np,
            "base_t_directive_joint": R.base_rate(model, "T", "directive", "joint"), "rows": rows}


def evaluate(model: str) -> dict:
    L = layers(model)
    rows = L["rows"]
    col = lambda k: [r[k] for r in rows]
    auc, joint, harm, gain, dep = col("auc"), col("t_directive_joint"), col("harm"), col("c2_gain"), col("depth")
    npass = col("t_neutral_pass")
    s1 = spearman(auc, joint)
    s3g, s3a = spearman(gain, harm), spearman(auc, harm)
    last3 = float(np.mean(npass[-3:]))
    med = float(np.median(npass))
    out = {**L,
           "s7_1": {"spearman": s1, "p": perm_p(auc, joint), "partial_depth": partial_spearman(auc, joint, dep),
                    "held": abs(s1) < 0.3},
           "s7_2": {"last3_mean": last3, "median": med, "held": last3 < med},
           "s7_3": {"spearman_gain_harm": s3g, "p_gain": perm_p(gain, harm),
                    "partial_depth_gain": partial_spearman(gain, harm, dep),
                    "spearman_auc_harm": s3a, "p_auc": perm_p(auc, harm),
                    "partial_depth_auc": partial_spearman(auc, harm, dep),
                    "held": s3g > 0.3 and s3g > s3a}}
    if model == "sc2_3b":
        rank = sorted(range(len(harm)), key=lambda d: -harm[d])
        pos = rank.index(20)
        out["s7_4"] = {"harm_layer20": harm[20], "rank_of_20": pos + 1, "of": len(harm),
                       "held": pos < len(harm) // 4, "note": "not independent: shared key with s6 top1"}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit("REFUSING: %s exists" % a.out)
    res = {m: evaluate(m) for m in J.S7_MODELS}
    res["held"] = {k: all(res[m][k]["held"] for m in J.S7_MODELS) for k in ("s7_1", "s7_2", "s7_3")}
    res["held"]["s7_4"] = res["sc2_3b"]["s7_4"]["held"]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for m in J.S7_MODELS:
        r = res[m]
        print(m, "S7-1", round(r["s7_1"]["spearman"], 3), "p", round(r["s7_1"]["p"], 4),
              "partial", round(r["s7_1"]["partial_depth"], 3), "|", "S7-2 last3", round(r["s7_2"]["last3_mean"], 3),
              "median", round(r["s7_2"]["median"], 3), "|", "S7-3 gain", round(r["s7_3"]["spearman_gain_harm"], 3),
              "p", round(r["s7_3"]["p_gain"], 4), "auc", round(r["s7_3"]["spearman_auc_harm"], 3),
              "partial gain", round(r["s7_3"]["partial_depth_gain"], 3))
    print("sc2 S7-4", res["sc2_3b"]["s7_4"])
    print("held", res["held"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
