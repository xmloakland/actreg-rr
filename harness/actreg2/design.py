"""Job enumeration for the single-card priority queue (plan §7.1) and the frozen design file.

A *job* is either a training run (produces one adapter) or an evaluation cell (one arm under
one prompt on the 66-task bench). Keys are stable strings, so every artifact on disk is
addressed by what it is, and a rerun skips whatever already exists.

The frozen design file `harness/frozen/design.json` is written once by `actreg2.freeze`
after the pilot and committed before the Stage-1 submission. The confirmatory blocks refuse
to run without it, which is what makes n, tau, and the F2 calibration pre-registered.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from . import config as K

FROZEN = os.path.join(K.HARNESS, "frozen", "design.json")

# Estimated minutes on one RTX 3090 (paper 1's timings; F2 training estimated, pilot measures)
TRAIN_MIN = {"F1": 0.5, "F3": 0.5, "F2": 1.5}
EVAL_MIN = 4.0                 # one 66-task cell at 3B
SIZE_FACTOR = {"qwen3b": 1.0, "sc2_3b": 1.0, "granite3b": 1.0, "qwen7b": 2.5}


@dataclass(frozen=True)
class Train:
    model: str
    family: str
    objective: str
    gate: str | None           # "sel" / "sat" / None (task-only is gate-independent)
    lam: float
    lr: float
    seed: int

    @property
    def key(self) -> str:
        g = self.gate or "nogate"
        return "%s__%s__%s__%s__lam%g__lr%g__s%d" % (self.model, self.family, self.objective,
                                                     g, self.lam, self.lr, self.seed)

    def minutes(self) -> float:
        return TRAIN_MIN[self.family] * SIZE_FACTOR[self.model]


@dataclass(frozen=True)
class Eval:
    model: str
    arm: str                   # "base" / "incontext" / Train.key
    prompt: str                # "neutral" / "directive"
    surface: str = "bench"     # "bench" (66 tasks) or "dev" (calibration only)

    @property
    def key(self) -> str:
        return "%s__%s__%s" % (self.surface, self.arm, self.prompt)

    def minutes(self) -> float:
        return EVAL_MIN * SIZE_FACTOR[self.model] * (0.4 if self.surface == "dev" else 1.0)


def load_frozen(required: bool = True) -> dict:
    if not os.path.exists(FROZEN):
        if required:
            raise SystemExit("REFUSING TO RUN: %s does not exist. Run the pilot, then "
                             "`python -m actreg2.freeze`, and commit the file before Stage 1."
                             % FROZEN)
        return {}
    with open(FROZEN, encoding="utf-8") as f:
        return json.load(f)


def seeds_for(model: str, family: str, start: int, n: int) -> list:
    """The first n seeds from `start` whose (model, family, seed) group is not excluded.

    Pre-registered rule for non-finite training: the whole group (every objective and gate
    cell of that family and seed) is excluded, so the within-seed pairing stays intact, and
    the next unused seed replaces it. At most max(1, n // 10) replacements per family; more
    means the family's training is unstable, which halts the study for review and is
    reported, never absorbed."""
    from . import store as S
    bad = S.excluded_seeds(model, family)
    cap = max(1, n // 10)
    n_bad_used = len([b for b in bad if b >= start])
    if n_bad_used > cap:
        raise SystemExit("HALT: %d non-finite (%s, %s) seed groups exceed the pre-registered "
                         "limit of %d replacements; the family's training is unstable"
                         % (n_bad_used, model, family, cap))
    out, s = [], start
    while len(out) < n:
        if s not in bad:
            out.append(s)
        s += 1
    return out


def _core_cells(model, family, lam, lr, seeds):
    """The seven cells per seed of plan §3.3, seed-major."""
    jobs = []
    for s in seeds:
        task = Train(model, family, "task", None, 0.0, lr, s)
        p_sel = Train(model, family, "probe", "sel", lam, lr, s)
        p_sat = Train(model, family, "probe", "sat", lam, lr, s)
        h_sel = Train(model, family, "sham", "sel", lam, lr, s)
        h_sat = Train(model, family, "sham", "sat", lam, lr, s)
        jobs += [task, p_sel, p_sat, h_sel, h_sat]
        jobs += [Eval(model, task.key, "neutral"), Eval(model, task.key, "directive"),
                 Eval(model, p_sel.key, "neutral"), Eval(model, p_sel.key, "directive"),
                 Eval(model, p_sat.key, "neutral"),
                 Eval(model, h_sel.key, "neutral"), Eval(model, h_sat.key, "neutral")]
    return jobs


def _deterministic(model):
    return [Eval(model, "base", "neutral"), Eval(model, "base", "directive")]


def block_jobs(block: str, frozen: dict | None = None) -> list:
    """Jobs of one block, in execution order. Blocks 1-4 need the frozen design."""
    fz = frozen if frozen is not None else load_frozen()
    n = int(fz["n_confirm"])
    c0 = K.SEEDS["confirm"][0]
    m0 = K.PRIMARY_MODEL
    if block == "1":
        return _deterministic(m0) + _core_cells(m0, "F1", K.F1_LAMBDA, K.F1_LR,
                                                seeds_for(m0, "F1", c0, n))
    if block == "2":
        f2 = fz["F2"]
        return _core_cells(m0, "F2", float(f2["lambda"]), float(f2["lr"]),
                           seeds_for(m0, "F2", c0, n))
    if block == "3":
        jobs = [Eval(m0, "incontext", "directive"), Eval(m0, "incontext", "neutral")]
        ex = K.SEEDS["explore"]
        for s in seeds_for(m0, "F3", ex[0], len(ex)):
            task = Train(m0, "F3", "task", None, 0.0, K.F1_LR, s)
            p = Train(m0, "F3", "probe", "sel", K.F1_LAMBDA, K.F1_LR, s)
            h = Train(m0, "F3", "sham", "sel", K.F1_LAMBDA, K.F1_LR, s)
            jobs += [task, p, h, Eval(m0, task.key, "neutral"), Eval(m0, task.key, "directive"),
                     Eval(m0, p.key, "neutral"), Eval(m0, p.key, "directive"),
                     Eval(m0, h.key, "neutral")]
        return jobs
    if block == "4":
        jobs = []
        for m in ("qwen7b", "sc2_3b", "granite3b"):
            lam = float(fz["rq3"][m]["lambda"])
            jobs += _deterministic(m)
            rq = K.SEEDS["rq3"]
            for s in seeds_for(m, "F1", rq[0], len(rq)):
                task = Train(m, "F1", "task", None, 0.0, K.F1_LR, s)
                p = Train(m, "F1", "probe", "sel", lam, K.F1_LR, s)
                h = Train(m, "F1", "sham", "sel", lam, K.F1_LR, s)
                jobs += [task, p, h, Eval(m, task.key, "neutral"), Eval(m, task.key, "directive"),
                         Eval(m, p.key, "neutral"), Eval(m, p.key, "directive"),
                         Eval(m, h.key, "neutral")]
        return jobs
    raise ValueError("unknown block %r (blocks are 1-4; the pilot is `actreg2.pilot`)" % block)


def pilot_jobs(item: str) -> list:
    """Pilot items that are plain train/eval jobs (plan §8). Calibration and the full-FT
    fit check are separate commands because they select or measure rather than evaluate."""
    m0 = K.PRIMARY_MODEL
    if item == "sd":
        # F1 at every gate cell on bench v3, pilot seeds: sets n (incl. the H2 DiD SD)
        jobs = _deterministic(m0)
        for s in K.SEEDS["pilot"]:
            task = Train(m0, "F1", "task", None, 0.0, K.F1_LR, s)
            cells = [task] + [Train(m0, "F1", o, g, K.F1_LAMBDA, K.F1_LR, s)
                              for o in ("probe", "sham") for g in ("sel", "sat")]
            jobs += cells + [Eval(m0, c.key, "neutral") for c in cells]
        return jobs
    if item == "f2feas":
        # F2 feasibility: dev split only, never the bench
        jobs = []
        for s in K.SEEDS["pilot_f2"]:
            t = Train(m0, "F2", "task", None, 0.0, 3e-4, s)
            p = Train(m0, "F2", "probe", "sel", K.F1_LAMBDA, 3e-4, s)
            jobs += [t, p, Eval(m0, t.key, "neutral", "dev"), Eval(m0, p.key, "neutral", "dev")]
        return jobs
    raise ValueError(item)


def estimate(jobs: list) -> dict:
    tr = [j for j in jobs if isinstance(j, Train)]
    ev = [j for j in jobs if isinstance(j, Eval)]
    mins = sum(j.minutes() for j in jobs)
    return {"train": len(tr), "eval": len(ev), "gpu_hours": round(mins / 60, 1)}
