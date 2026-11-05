"""G1 statistics: pure functions on numbers (no file access) for the ClassEval confirmatory design.

Outcome arrays are (seeds x tasks) with NaN where a task is excluded for a model (prompt over the
budget). Every bootstrap here is the design's hierarchical bootstrap: one draw of the TASKS
(multinomial counts over the task list, shared by every arm and every group of a draw, so task
difficulty is paired), and within each arm a draw of its SEEDS (training runs); for Paper K also
a draw of the 16 GROUPS. The statistic of a draw is recomputed from the weighted means, so
excluded tasks drop out of each mean by weight, not by imputation. Percentile 95% intervals.
"""
from __future__ import annotations

import numpy as np

B_MAIN, SEED_MAIN = 10000, 20261104        # hierarchical bootstrap (DESIGN.md)
B_GROUPS, SEED_GROUPS = 2000, 0            # Paper K's own over-groups bootstrap (rule_compare_oos)
ALPHA = 0.05


def task_weights(n_tasks: int, b: int, rng: np.random.Generator) -> np.ndarray:
    """(b, n_tasks) multinomial counts: each draw resamples the tasks with replacement."""
    idx = rng.integers(0, n_tasks, size=(b, n_tasks))
    w = np.zeros((b, n_tasks))
    np.add.at(w, (np.arange(b)[:, None], idx), 1.0)
    return w


def seed_weights(n_seeds: int, b: int, rng: np.random.Generator) -> np.ndarray:
    return task_weights(n_seeds, b, rng)


def point(x: np.ndarray) -> float:
    """Mean over seeds of each seed's mean over its present tasks."""
    return float(np.nanmean(np.nanmean(np.asarray(x, float), axis=1)))


def boot_arm(x: np.ndarray, w_task: np.ndarray, w_seed: np.ndarray) -> np.ndarray:
    """(b,) bootstrap means of one arm: per seed the task-weighted mean over present tasks, then the
    seed-weighted mean over seeds. A draw with no present task gives NaN for that seed."""
    x = np.asarray(x, float)
    present = ~np.isnan(x)
    x0 = np.where(present, x, 0.0)
    num, den = x0 @ w_task.T, present.astype(float) @ w_task.T          # (n_seeds, b)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_seed = num / den
    ok = ~np.isnan(per_seed)
    ws = w_seed.T * ok
    return np.where(ws.sum(0) > 0, np.nansum(per_seed * ws, 0) / np.maximum(ws.sum(0), 1e-12), np.nan)


def interval(draws: np.ndarray) -> tuple[float, float]:
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    lo, hi = np.percentile(d, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


def k_paired(groups: list[tuple], arms: dict, b: int = B_MAIN, seed: int = SEED_MAIN) -> dict:
    """Paired difference over groups for Paper K (DESIGN.md "Analysis").

    groups: [(name, stem_a, stem_b)]: the arm of rule a and of rule b in each group (the same stem
    gives a difference of exactly zero in every draw and needs no array). arms: stem -> (seeds x
    tasks) array, rows in seed order (400, 401, 402), the same task columns throughout. Statistic:
    mean over groups of (mean of a - mean of b). Primary draw: GROUPS FIXED (strata), tasks
    resampled (shared by every arm), seeds resampled within each group with ONE draw shared by its
    two arms (a seed fixes the data order and, within a family, the initialisation, so the two
    settings of a group are paired by seed). Comparison line only: the same draws with the groups
    also resampled."""
    rng = np.random.default_rng(seed)
    stems = sorted({s for _, a, c in groups if a != c for s in (a, c)})
    n_t = arms[stems[0]].shape[1] if stems else 1
    wt = task_weights(n_t, b, rng)
    pt = {s: point(arms[s]) for s in stems}
    d_pt = np.array([0.0 if a == c else pt[a] - pt[c] for _, a, c in groups])
    rows = []
    for _, a, c in groups:
        if a == c:
            rows.append(np.zeros(b))
            continue
        if arms[a].shape[0] != arms[c].shape[0]:
            raise ValueError("paired seeds need the same number of seeds in %s and %s" % (a, c))
        ws = seed_weights(arms[a].shape[0], b, rng)
        rows.append(boot_arm(arms[a], wt, ws) - boot_arm(arms[c], wt, ws))
    d_bt = np.stack(rows)                                                  # (G, b)
    lo, hi = interval(d_bt.mean(0))
    gi = rng.integers(0, len(groups), size=(b, len(groups)))
    glo, ghi = interval(d_bt[gi, np.arange(b)[:, None]].mean(1))
    return {"estimate": float(d_pt.mean()), "lo": lo, "hi": hi, "n_groups": len(groups),
            "n_differ": int(sum(a != c for _, a, c in groups)),
            "n_a_better": int((d_pt > 0).sum()), "n_a_worse": int((d_pt < 0).sum()),
            "per_group": {g: float(d) for (g, _, _), d in zip(groups, d_pt)},
            "groups_resampled": {"lo": glo, "hi": ghi, "role": "comparison line only, never a verdict"},
            "b": b, "seed": seed,
            "method": "hierarchical bootstrap: groups fixed, tasks shared, seeds paired within group"}


def k_groups_only(per_group: dict, b: int = B_GROUPS, seed: int = SEED_GROUPS) -> dict:
    """Paper K's own interval: the per-group differences resampled over groups only."""
    d = np.array(list(per_group.values()), float)
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), size=(b, len(d)))].mean(1)
    lo, hi = interval(draws)
    return {"estimate": float(d.mean()), "lo": lo, "hi": hi, "b": b, "seed": seed,
            "method": "bootstrap over groups only (as rule_compare_oos)"}


def arm_interval(x: np.ndarray, b: int = B_MAIN, seed: int = SEED_MAIN) -> dict:
    rng = np.random.default_rng(seed)
    wt = task_weights(x.shape[1], b, rng)
    lo, hi = interval(boot_arm(x, wt, seed_weights(x.shape[0], b, rng)))
    return {"estimate": point(x), "lo": lo, "hi": hi}


def arm_minus_base(x: np.ndarray, base: np.ndarray, b: int = B_MAIN, seed: int = SEED_MAIN) -> dict:
    """Arm mean minus the base model's mean (one row), tasks shared, seeds within the arm."""
    rng = np.random.default_rng(seed)
    wt = task_weights(x.shape[1], b, rng)
    d = boot_arm(x, wt, seed_weights(x.shape[0], b, rng)) - boot_arm(base, wt, np.ones((b, 1)))
    lo, hi = interval(d)
    return {"estimate": point(x) - point(base), "lo": lo, "hi": hi}


def c_pooled(pairs: dict, b: int = B_MAIN, seed: int = SEED_MAIN) -> dict:
    """Paper C's pooled paired difference: pairs = model -> (seeds x tasks) array of facade minus
    orig per task (paired by seed). Pooled = equal-weight mean over models of the mean over
    seeds. Draw: tasks shared across models, seed pairs within each model; models are strata."""
    rng = np.random.default_rng(seed)
    n_t = next(iter(pairs.values())).shape[1]
    wt = task_weights(n_t, b, rng)
    per_model = {m: point(d) for m, d in pairs.items()}
    draws = np.mean([boot_arm(d, wt, seed_weights(d.shape[0], b, rng)) for d in pairs.values()], 0)
    lo, hi = interval(draws)
    return {"estimate": float(np.mean(list(per_model.values()))), "lo": lo, "hi": hi,
            "per_model": per_model, "b": b, "seed": seed,
            "method": "hierarchical bootstrap: tasks (shared), seed pairs within model, model = stratum"}


# =========================================================================== verdicts
def v_superior(lo: float, hi: float) -> str:
    """K-G1 (primary): held when lo > 0; not held when hi < 0; otherwise not resolved."""
    if lo > 0:
        return "held"
    return "not held" if hi < 0 else "not resolved"


def v_noninferior(est: float, lo: float, margin: float) -> str:
    """K-G1-NI (secondary): held when lo > -margin; not held when the estimate is a loss >= margin.
    Held here does not mean the result replicated (DESIGN.md)."""
    if lo > -margin:
        return "held"
    return "not held" if est <= -margin else "not resolved"


def v_negative(results: list[dict]) -> str:
    """K-G2: held when every interval is below zero; not held when any estimate is >= 0."""
    if all(r["hi"] < 0 for r in results):
        return "held"
    return "not held" if any(r["estimate"] >= 0 for r in results) else "not resolved"


def v_equivalent(est: float, lo: float, hi: float, margin: float) -> str:
    """K-G4: held when the interval lies inside (-margin, margin); not held when it lies wholly
    at or beyond one margin; otherwise not resolved."""
    if -margin < lo and hi < margin:
        return "held"
    return "not held" if lo >= margin or hi <= -margin else "not resolved"


def v_positive(est: float, lo: float, p: float | None, alpha: float = ALPHA) -> str:
    """C-G1: held when lo > 0 and the sign-flip p < alpha; not held when the estimate <= 0."""
    if lo > 0 and p is not None and p < alpha:
        return "held"
    return "not held" if est <= 0 else "not resolved"


def v_below_zero(est: float, hi: float) -> str:
    """C-G3: held when the interval is below zero; not held when the estimate >= 0."""
    if hi < 0:
        return "held"
    return "not held" if est >= 0 else "not resolved"
