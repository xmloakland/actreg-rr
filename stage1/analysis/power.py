"""Sample-size planning for the paper-2 Stage-1 protocol from paper 1's per-seed data.

The unit of analysis is the training run (seed), as in paper 1: each confirmatory contrast
is a paired comparison of per-seed cell means over a fixed task set. For a seedless
comparator (the untouched base, prompt-only) the per-seed difference is taken against its
single cell mean.

Planning uses the paired t-test's noncentral-t power at a smallest effect size of interest
(SESOI), with the seed-level SD taken at the one-sided upper confidence bound of the
paper-1 estimate so that small pilot samples do not flatter the design.
"""
import numpy as np
import pandas as pd
from scipy import stats

SEEDLESS = {"base", "prompt_only", "steering"}


def load(path):
    return pd.read_csv(path, dtype={"seed": str}, keep_default_na=False,
                       na_values={"mean_red": [""]})


def cell_means(df, metric):
    return (df.groupby(["source", "model", "arm", "prompt", "seed"])[metric]
              .mean().rename("value").reset_index())


def comparator(arm, prompt, source):
    """Paper 1 stores base-under-directive as 'base' (repro) or 'prompt_only' (confirmatory)."""
    if arm == "base" and prompt == "directive" and source == "confirm3":
        return "prompt_only"
    return arm


def seed_diffs(df, source, model, a, b, prompt, metric):
    """Per-seed differences a - b for one model/prompt/metric. Returns a Series by seed."""
    cm = cell_means(df[(df.source == source) & (df.model == model) & (df.prompt == prompt)],
                    metric)
    A = cm[cm.arm == a].set_index("seed")["value"]
    b = comparator(b, prompt, source)
    B = cm[cm.arm == b].set_index("seed")["value"]
    if A.empty or B.empty:
        raise KeyError(f"no cells for {source}/{model}/{a} or {b} under {prompt}")
    if b in SEEDLESS:
        if len(B) != 1:
            raise ValueError(f"seedless comparator {b} has {len(B)} cells")
        return A - B.iloc[0]
    common = A.index.intersection(B.index)
    return (A.loc[common] - B.loc[common]).sort_index()


def sd_upper(sd, n, conf=0.8):
    """One-sided upper confidence bound on a normal SD estimated from n values."""
    if n < 2:
        return float("nan")
    return float(sd * np.sqrt((n - 1) / stats.chi2.ppf(1 - conf, n - 1)))


def power_paired(delta, sd, n, alpha=0.05, sided=2):
    """Power of the one-sample / paired t-test on n per-seed differences."""
    if n < 2 or sd <= 0:
        return float("nan")
    df = n - 1
    ncp = delta / (sd / np.sqrt(n))
    tcrit = stats.t.ppf(1 - alpha / sided, df)
    # scipy's nct.cdf can return nan far into a tail; those tails are 0 / 1 to within
    # floating point, so treat a nan tail as empty.
    if sided == 2:
        ncp = abs(ncp)   # the two-sided test is symmetric in the sign of the effect
    upper = stats.nct.sf(tcrit, df, ncp)
    lower = stats.nct.cdf(-tcrit, df, ncp) if sided == 2 else 0.0
    upper = 1.0 if np.isnan(upper) else upper
    lower = 0.0 if np.isnan(lower) else lower
    return float(min(1.0, upper + lower))


def n_required(delta, sd, power=0.9, alpha=0.05, sided=2, n_max=200):
    for n in range(2, n_max + 1):
        if power_paired(delta, sd, n, alpha, sided) >= power:
            return n
    return None


def simulate_power(delta, sd, n, alpha=0.05, reps=4000, seed=0):
    """Monte-Carlo check of power_paired (normal seeds, two-sided t-test)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(delta, sd, size=(reps, n))
    p = stats.ttest_1samp(x, 0.0, axis=1).pvalue
    return float((p < alpha).mean())


def tost_n_required(sd, bound, true_diff=0.0, power=0.8, alpha=0.05, n_max=400, reps=4000,
                    seed=0):
    """Seeds needed for a paired TOST equivalence test within +/-bound (simulation)."""
    rng = np.random.default_rng(seed)
    for n in range(3, n_max + 1):
        x = rng.normal(true_diff, sd, size=(reps, n))
        m, se = x.mean(1), x.std(1, ddof=1) / np.sqrt(n)
        tcrit = stats.t.ppf(1 - alpha, n - 1)
        ok = ((m - tcrit * se) > -bound) & ((m + tcrit * se) < bound)
        if ok.mean() >= power:
            return n
    return None


def preserve_flags(df, source, model, arm, margin, prompt="neutral"):
    """Per-seed indicator: did this run keep neutral pass >= base neutral pass - margin?"""
    cm = cell_means(df[(df.source == source) & (df.model == model) & (df.prompt == prompt)],
                    "pass")
    base = cm[cm.arm == "base"]["value"]
    if len(base) != 1:
        raise ValueError(f"expected one base cell for {source}/{model}, got {len(base)}")
    runs = cm[cm.arm == arm].set_index("seed")["value"].sort_index()
    return runs >= float(base.iloc[0]) - margin - 1e-9


def fisher_n_required(p1, p0, power=0.9, alpha=0.05, n_max=120, reps=2000, seed=0):
    """Runs per arm for a one-sided Fisher exact test of p1 > p0 (simulation)."""
    rng = np.random.default_rng(seed)
    for n in range(4, n_max + 1):
        x1 = rng.binomial(n, p1, reps)
        x0 = rng.binomial(n, p0, reps)
        # Precompute the one-sided p-value for every (x1, x0) table at this n.
        pv = np.array([[stats.fisher_exact([[a, n - a], [b, n - b]],
                                           alternative="greater").pvalue
                        for b in range(n + 1)] for a in range(n + 1)])
        if (pv[x1, x0] < alpha).mean() >= power:
            return n
    return None


def load_sweep(path):
    return pd.read_csv(path, dtype={"target": str, "seed": int}, keep_default_na=False)


def sweep_runs(sw, model, arm, target):
    """Per-seed pass for one sweep cell. task-only is gate-independent (target 'None')."""
    t = "None" if arm == "task_only" else target
    r = sw[(sw.model == model) & (sw.arm == arm) & (sw.target == t)]
    return r.set_index("seed")["pass"].sort_index()


def did_runs(sw, model, lo="0.19", hi="0.93"):
    """Gate x direction difference-in-differences per seed:
    [ActReg(lo) - ActReg(hi)] - [sham(lo) - sham(hi)]."""
    a = sweep_runs(sw, model, "actreg", lo) - sweep_runs(sw, model, "actreg", hi)
    s = sweep_runs(sw, model, "sham", lo) - sweep_runs(sw, model, "sham", hi)
    return (a - s).dropna()
