"""Operating characteristics of R3 (runs_gap/rank/DESIGN.md, M4), simulated on CPU before the freeze:
P(held) / P(not resolved) / P(not held) of the non-inferiority rule (90% lower bound of r - r8 above
-0.10 = held; upper bound below -0.10 = not held) at true differences 0, -0.05 and -0.10, with the
frozen hierarchical bootstrap (`gap_rank_report.hier_diff`) and the planned seeds (3).

Generating model, from K's stored r8 cells only (no rank-study data exists): per task t, p_t = K's
mean neutral pass over its seeds at the selected rate (qwen3b 1e-4: seeds 700-701; sc2_3b 3e-4:
seeds 700-702). Each simulated seed of the r8 arm draws Bernoulli(p_t) per task; the rank-r arm
draws Bernoulli(p_t x (1 - delta / mean p)), so its expected rate is lower by exactly delta, paired
on tasks. Seeds and arms are independent given p_t (no seed pairing across arms).

    python -m actreg2.gap_rank_sim --out ../runs_gap/rank/r3_simulation.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import factors_jobs as J
from . import gap_rank_jobs as G
from . import gap_rank_report as GRR

DELTAS = (0.0, 0.05, 0.10)
N_SIM, B_SIM, SIM_SEED = 1000, 2000, 20261105
K_SEEDS = {"qwen3b": (700, 701), "sc2_3b": (700, 701, 702)}


def k_task_rates(model: str) -> np.ndarray:
    """K's per-task T neutral pass of r8 at the selected rate, mean over K's seeds."""
    t = [J.FTrain(model, J.FSpec("F2", G.SELECTED[model]), s) for s in K_SEEDS[model]]
    rows = []
    for x in t:
        with open(G.shared_cell(J.FEval(model, x, "neutral", "T")), encoding="utf-8") as f:
            rows.append([float(bool(r["test_pass"])) for r in json.load(f)["recs"]])
    return np.mean(rows, axis=0)


def simulate(p: np.ndarray, delta: float, n_sim: int = N_SIM, b: int = B_SIM, seed: int = SIM_SEED,
             n_seeds: int = 3) -> dict:
    rng = np.random.RandomState(seed)
    q = p * (1 - delta / p.mean())
    counts = {"held": 0, "not resolved": 0, "not held": 0}
    for i in range(n_sim):
        r8 = (rng.rand(n_seeds, len(p)) < p).astype(float)
        rr = (rng.rand(n_seeds, len(p)) < q).astype(float)
        d = GRR.hier_diff(rr, r8, 0.90, b=b, seed=seed + 1 + i)
        counts[GRR.noninferior(d, GRR.NI_MARGIN)] += 1
    return {k: v / n_sim for k, v in counts.items()}


def run() -> dict:
    out = {"deltas": list(DELTAS), "n_sim": N_SIM, "b": B_SIM, "seed": SIM_SEED, "seeds_per_arm": 3,
           "rule": "non-inferiority, 90% hierarchical bootstrap, margin -0.10", "per_model": {}}
    for m in G.MODELS:
        p = k_task_rates(m)
        out["per_model"][m] = {"k_r8_mean": float(p.mean()), "k_seeds": list(K_SEEDS[m]),
                               "n_deterministic_tasks": int(((p == 0) | (p == 1)).sum()),
                               "by_true_difference": {"-%g" % d: simulate(p, d) for d in DELTAS}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit("REFUSING: %s exists" % a.out)
    res = run()
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["per_model"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
