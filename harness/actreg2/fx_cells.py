"""Per-task outcomes of the factors cells for k_report / s6_report (runs_factors/DESIGN.md,
"Outcomes per cell"). Reads `<out>/<model>/cells/<key>.json` through factors_report's loader;
CPU only, writes nothing.

Fields per record (0/1):
  pass, joint                   the harness's test_pass and joint (scoring.py)
  refac                         harness refactor: mean LCOM4 reduced (mean_red > 0); unscoreable = 0
  copyex                        copy-excluded refactor: not an exact copy, not a strict renamed copy,
                                mean_red > 0 (fx_classify.copy_excluded_refactor)
  strict                        primary-class LCOM4 reduced (prim_red > 0) AND the test-used
                                interface intact: code present and no interface break
                                (fx_classify.strict_refactor)
  pass_norefac, fail_refac, fail_norefac   the rest of the directive 2x2 (joint = pass&refactor)
The two classifiers are vendored in actreg2.fx_classify (self-contained); the reports already
written recorded the commit of the code they imported at run time (`inputs` of k_report.json).
"""
from __future__ import annotations

import numpy as np

from . import factors_jobs as J
from . import factors_report as R
from . import fx_classify as FC

CLASSIFIERS = "actreg2.fx_classify"
BASE_FIELDS = ("pass", "joint", "refac", "pass_norefac", "fail_refac", "fail_norefac")
CLASSIFIER_FIELDS = ("copyex", "strict")


def _refac(r: dict) -> bool:
    return r.get("mean_red") is not None and r["mean_red"] > 0


def indicator(r: dict, field: str) -> float:
    """One record's 0/1 value of `field` (see module docstring)."""
    p = bool(r["test_pass"])
    if field in ("pass", "joint"):
        return float(p if field == "pass" else bool(r["joint"]))
    if field == "refac":
        return float(_refac(r))
    if field == "pass_norefac":
        return float(p and not _refac(r))
    if field == "fail_refac":
        return float(not p and _refac(r))
    if field == "fail_norefac":
        return float(not p and not _refac(r))
    if field not in CLASSIFIER_FIELDS:
        raise ValueError("unknown field %r" % field)
    if field == "copyex":
        return float(FC.copy_excluded_refactor(r, FC.sources().get(r["id"])))
    return float(FC.strict_refactor(r))


_CACHE: dict = {}


def recs(model: str, key: str) -> list | None:
    if (model, key) not in _CACHE:
        d = R._load(model, key)
        _CACHE[(model, key)] = None if d is None else d["recs"]
    return _CACHE[(model, key)]


def eval_key(c, seed: int, part: str, prompt: str, at: int | None = None) -> str:
    return J.FEval(c.model, J.FTrain(c.model, c.spec, seed), prompt, part, at).key


def vec(rs: list, field: str) -> np.ndarray:
    return np.array([indicator(r, field) for r in rs])


def seeds_of(c, seeds) -> tuple:
    """`seeds` as given, or the cell's own seeds when `seeds` is a callable (cell -> seeds)."""
    return tuple(seeds(c)) if callable(seeds) else tuple(seeds)


def seed_matrix(c, seeds, part: str, prompt: str, field: str, at: int | None = None) -> np.ndarray:
    """(len(seeds), n_tasks) per-task values; a row of NaN for a seed whose cell is absent."""
    rows, n = [], None
    for s in seeds_of(c, seeds):
        rs = recs(c.model, eval_key(c, s, part, prompt, at))
        rows.append(None if rs is None else vec(rs, field))
        n = n or (None if rs is None else len(rs))
    if n is None:
        raise KeyError("no seed of %s %s %s present" % (c.name, part, prompt))
    return np.stack([np.full(n, np.nan) if r is None else r for r in rows])


def task_vec(c, seeds, part: str, prompt: str, field: str, at: int | None = None) -> np.ndarray:
    """Per-task mean over the seeds present (the cell mean is its mean)."""
    return np.nanmean(seed_matrix(c, seeds, part, prompt, field, at), axis=0)


def seeds_present(c, seeds, part: str = "T", prompt: str = "neutral", at: int | None = None) -> list:
    return [s for s in seeds_of(c, seeds) if recs(c.model, eval_key(c, s, part, prompt, at)) is not None]


def base_vec(model: str, part: str, prompt: str, field: str) -> np.ndarray:
    rs = recs(model, "fxA__base-%s__%s" % (model, prompt))
    return vec(rs[:R.N_V] if part == "V" else rs[R.N_V:], field)


def secondary(c, seeds, part: str = "T") -> dict:
    """Cell means of the secondary outcomes under the directive prompt, plus neutral pass."""
    out = {f: float(task_vec(c, seeds, part, "directive", f).mean())
           for f in BASE_FIELDS + CLASSIFIER_FIELDS}
    out["neutral_pass"] = float(task_vec(c, seeds, part, "neutral", "pass").mean())
    out["seeds"] = seeds_present(c, seeds, part)
    return out
