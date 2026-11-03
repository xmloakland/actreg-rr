"""Pure statistics for the factors reports (k_report, s6_report): task-level percentile
bootstrap, its hierarchical form (draws, then seeds, then tasks, paired across arms), row-wise
Spearman, nested eta-squared and k*. numpy / scipy only; no file access.

Convention: a bootstrap statistic receives, per named column, an array of shape (B,) (or (1,)
for the point estimate) and returns an array of the same shape.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import rankdata

B_DEFAULT, SEED_DEFAULT = 10000, 20261103


def task_weights(n: int, b: int, rng: np.random.RandomState) -> np.ndarray:
    """(b, n) resampling counts of n tasks with replacement; rows sum to n."""
    idx = rng.randint(0, n, size=(b, n))
    w = np.zeros((b, n))
    np.add.at(w, (np.repeat(np.arange(b), n), idx.ravel()), 1.0)
    return w


def interval(samples: np.ndarray, level: float = 0.95) -> tuple:
    """Percentile interval of finite bootstrap values (NaN, NaN if none are finite)."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if not len(s):
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def boot(cols: dict, stat, b: int = B_DEFAULT, seed: int = SEED_DEFAULT, level: float = 0.95) -> dict:
    """Percentile bootstrap over tasks: every column is a per-task vector over the same tasks
    (paired); tasks are resampled jointly. Returns value, lo, hi, level, b, seed."""
    names = list(cols)
    m = np.stack([np.asarray(cols[k], dtype=float) for k in names], axis=1)      # (n, c)
    point = stat({k: np.array([m[:, i].mean()]) for i, k in enumerate(names)})
    w = task_weights(m.shape[0], b, np.random.RandomState(seed))
    means = w @ m / m.shape[0]                                                    # (b, c)
    samp = stat({k: means[:, i] for i, k in enumerate(names)})
    lo, hi = interval(samp, level)
    return {"value": float(np.asarray(point).ravel()[0]), "lo": lo, "hi": hi, "level": level,
            "b": b, "seed": seed}


def spearman_rows(x, y: np.ndarray) -> np.ndarray:
    """Spearman of the fixed vector x with each row of y (shape (r, c)); ties averaged.
    A row without variance gives NaN."""
    rx = rankdata(np.asarray(x, dtype=float))
    ry = rankdata(np.atleast_2d(np.asarray(y, dtype=float)), axis=1)
    rx, ry = rx - rx.mean(), ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ry * rx).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)


def eta_nested(values: np.ndarray, groups) -> tuple:
    """(eta^2 within groups, eta^2 between groups) of cell values (shape (r, c) or (c,)) with
    one group label per column: SS_within / SS_total and SS_between / SS_total."""
    v = np.atleast_2d(np.asarray(values, dtype=float))
    g = np.asarray(groups)
    grand = v.mean(axis=1, keepdims=True)
    tot = ((v - grand) ** 2).sum(axis=1)
    between = np.zeros(v.shape[0])
    for lab in dict.fromkeys(g.tolist()):
        cols = g == lab
        between += cols.sum() * (v[:, cols].mean(axis=1) - grand[:, 0]) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        eb = np.where(tot > 0, between / np.where(tot > 0, tot, 1.0), np.nan)
    return 1.0 - eb, eb


def kstar(ks, curve: np.ndarray, all_value: np.ndarray, tol: float = 0.10):
    """Smallest k (in ascending `ks`) from which every k' >= k, and the all arm itself, is
    within tol of the all arm; inf when none (only all). curve: (r, len(ks)), all_value: (r,)."""
    c = np.atleast_2d(np.asarray(curve, dtype=float))
    ok = np.abs(c - np.asarray(all_value, dtype=float).reshape(-1, 1)) <= tol + 1e-12
    tail = np.flip(np.cumprod(np.flip(ok, axis=1), axis=1), axis=1).astype(bool)   # ok from j on
    out = np.full(c.shape[0], np.inf)
    for j in range(len(ks) - 1, -1, -1):
        out = np.where(tail[:, j], ks[j], out)
    return out


def hier_arm(x: np.ndarray, w: np.ndarray, seed_idx: np.ndarray, draw_idx: np.ndarray | None = None) -> np.ndarray:
    """One arm's bootstrap means. x: (D, S, n) per-task values (D draws; D = 1 for a fixed set),
    NaN for a missing seed; w: (B, n) task weights; seed_idx: (B, S) resampled seed positions
    (shared across arms: paired); draw_idx: (B, D) resampled draws or None (no draw level).
    Returns (B,) = mean over resampled draws of the mean over resampled seeds of the
    task-weighted mean."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[None]
    n = x.shape[2]
    tm = np.einsum("bn,dsn->bds", w, np.nan_to_num(x)) / n                    # (B, D, S)
    present = ~np.isnan(x[:, :, 0])                                           # (D, S)
    rows = np.arange(w.shape[0])[:, None]
    per_draw = []
    for d in range(x.shape[0]):
        pick = present[d][seed_idx]                                           # (B, S)
        vals = tm[:, d, :][rows, seed_idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            per_draw.append(np.where(pick.any(axis=1), (vals * pick).sum(axis=1) / pick.sum(axis=1), np.nan))
    pd_ = np.stack(per_draw, axis=1)                                          # (B, D)
    if draw_idx is None:
        return np.nanmean(pd_, axis=1) if pd_.shape[1] > 1 else pd_[:, 0]
    return np.nanmean(pd_[rows, draw_idx], axis=1)


def point_arm(x: np.ndarray) -> float:
    """Point estimate matching hier_arm: mean over draws of the mean over present seeds."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[None]
    with warnings.catch_warnings():                                           # absent seed rows
        warnings.simplefilter("ignore", RuntimeWarning)
        per_seed = np.nanmean(x, axis=2)                                      # (D, S)
        return float(np.nanmean(np.nanmean(per_seed, axis=1)))


def three_way(lo: float, hi: float, line: float = 0.0) -> str:
    """'held' when the interval lies above the line, 'not held' when below, else 'not resolved'."""
    if lo > line:
        return "held"
    if hi < line:
        return "not held"
    return "not resolved"
