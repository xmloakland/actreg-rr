"""Stability of the probe ranking under resampling of the probe's training pairs (s6, CPU only).

Reads the features `probe_rank` cached (`<rank_dir>/<model>_features.npz`), draws B bootstrap
samples of the 96 pairs (a resampled pair keeps both its texts and its group, so a duplicate
never straddles a fold), re-ranks the layers by 5-fold GroupKFold C0 AUC in each, and reports per
k: each layer's probability of being in the top k, and the mean Jaccard overlap of the bootstrap
top-k with the frozen ranking's top-k. Rule fixed in DESIGN_s6.md: a mean Jaccard below 0.5 at k
declares the ranking at that k indistinguishable from noise.

    python -m actreg2.probe_boot --model qwen3b [--b 100]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import probe_rank as PR

B_DEFAULT = 100
BOOT_SEED = 20261101
NOISE_JACCARD = 0.5


def boot_rankings(F: np.ndarray, y: np.ndarray, g: np.ndarray, b: int, seed: int = BOOT_SEED):
    """b rankings of decoder layers (hidden state h -> layer h - 1), best first."""
    rng = np.random.RandomState(seed)
    pairs = np.unique(g)
    rows = {p: np.flatnonzero(g == p) for p in pairs}
    n_layers = F.shape[1] - 1
    out = []
    for i in range(b):
        pick = rng.choice(pairs, len(pairs), replace=True)
        idx = np.concatenate([rows[p] for p in pick])
        gg = g[idx]                   # copies of one pair share its group, so they share a fold
        aucs = {h - 1: PR.cv_auc(F[idx, h], y[idx], gg, BOOT_SEED + i) for h in range(1, n_layers + 1)}
        out.append(sorted(aucs, key=lambda d: (-aucs[d], -d)))
    return out


def stability(frozen: list, boots: list, ks) -> dict:
    res = {}
    n = len(frozen)
    for k in ks:
        top = set(frozen[:k])
        jac = [len(top & set(r[:k])) / len(top | set(r[:k])) for r in boots]
        p_in = {d: float(np.mean([d in r[:k] for r in boots])) for d in range(n)}
        res[str(k)] = {"mean_jaccard": float(np.mean(jac)), "p_in_top": p_in,
                       "noise": bool(np.mean(jac) < NOISE_JACCARD)}
    return res


def main(argv=None) -> int:
    from . import factors_jobs as J
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--b", type=int, default=B_DEFAULT)
    a = ap.parse_args(argv)
    out = os.path.join(PR.rank_dir(), "%s_boot.json" % a.model)
    if os.path.exists(out):
        raise SystemExit("REFUSING: %s exists" % out)
    z = np.load(PR.features_path(a.model))
    boots = boot_rankings(z["F0"], z["y"], z["g"], a.b)
    res = {"model": a.model, "b": a.b, "seed": BOOT_SEED, "rule_noise_jaccard_below": NOISE_JACCARD,
           "by_k": stability(PR.load_ranking(a.model), boots, J.S6_KS), "rankings": boots}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(a.model, {k: round(v["mean_jaccard"], 3) for k, v in res["by_k"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
