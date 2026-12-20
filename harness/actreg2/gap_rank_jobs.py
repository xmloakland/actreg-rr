"""Cells, keys, shared-cell routing and costs of gap study G3: LoRA rank at the selected learning
rate (runs_gap/rank/DESIGN.md, frozen as tag rank-design-v1). Torch-free.

Rank 8 at alpha 16 is K's F2@all: those cells are built with the plain `factors_jobs.FSpec`, so
their training and evaluation keys are K's keys and the stored cells in runs_factors are read, not
rerun (while `SHARE` is on: the reproduction gate turns it off if K's r8 cells do not reproduce).
Every other arm uses `RSpec`, an FSpec with `rank` and `alpha` fields whose tag names them
(`F2r16@all` for alpha = 2r, `F2r32a32@all` otherwise) and whose LoRA family is registered in
`config.FAMILIES` when this module is imported, so `nextexp.make_intervention`, `save_iv` and
`load_iv` build, store and reload it with the factor studies' code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from . import config as K
from . import factors_jobs as J

RANKS = (4, 8, 16, 32)
REF_RANK, REF_ALPHA = 8, 16.0       # K's F2
ALPHA_PER_RANK = 2.0                # default alpha = 2r: scale alpha/r = 2 at every rank
EXAMPLES = J.S5_EXAMPLES            # 200 examples seen
MODELS = ("qwen3b", "sc2_3b")
SELECTED = {"qwen3b": 1e-4, "sc2_3b": 3e-4}     # K's V-selected F2@all lr (k_report.md, s5)
NEIGHBOUR = {"qwen3b": 3e-4}                    # the next rate up in S5's grid, qwen3b only
SCALE1 = (32, 32.0)                             # rank 32 at alpha 32: scale 1 (M2)
ALPHA2 = tuple((r, ALPHA_PER_RANK * r) for r in RANKS)
# Groups in run (priority) order: (model, lr, seeds, arms as (rank, alpha)). The neighbour row
# runs last and is the first dropped when the budget runs out (DESIGN.md).
PLAN = (("qwen3b", 1e-4, (700, 701, 702), ALPHA2 + (SCALE1,)),
        ("sc2_3b", 3e-4, (700, 701, 702), ALPHA2),
        ("qwen3b", 3e-4, (700, 701), ((4, 8.0), (8, 16.0), (32, 64.0))))
SEEDS_ALL = (700, 701, 702)
PARTS = ("T",)                      # no V: the rate is K's, fixed (no selection), as in s7
STUDY = "g3rank"
SHARE = True                        # read K's r8 cells (off after a failed reproduction gate)
SHARE_BASE = True                   # read K's base cells (off if the gate's base part fails)

GAP_OUT = os.path.join(K.REPO, "runs_gap", "rank")
SHARED_OUT = os.path.join(K.REPO, "runs_factors")
ADAPTER_ROOT = os.environ.get("ACTREG2_GAP_ADAPTERS", r"<root>\actreg_gap\rank")
FORBIDDEN = ("runs", "runs_confirm", "runs_confirm2", "runs_s1b", "runs_next", "runs_factors")


def alpha_of(rank: int) -> float:
    """The default LoRA alpha of a rank (alpha = 2r)."""
    return ALPHA_PER_RANK * rank


def is_ref(rank: int, alpha: float) -> bool:
    return rank == REF_RANK and float(alpha) == REF_ALPHA


def family_of(rank: int, alpha: float | None = None) -> str:
    """config.FAMILIES name: 'F2' for K's r8/a16, 'F2r<r>' for alpha = 2r, else 'F2r<r>a<alpha>'."""
    alpha = alpha_of(rank) if alpha is None else float(alpha)
    if is_ref(rank, alpha):
        return "F2"
    if alpha == alpha_of(rank):
        return "F2r%d" % rank
    return "F2r%da%g" % (rank, alpha)


def register_families() -> None:
    """Add every planned arm's family (F2's targets, its rank and alpha) to config.FAMILIES; F2
    itself is checked to be rank 8, alpha 16."""
    f2 = K.FAMILIES["F2"]
    if f2["rank"] != REF_RANK or f2["alpha"] != REF_ALPHA:
        raise SystemExit("REFUSING: F2 is rank %s alpha %s; the rank study assumes rank 8, alpha 16"
                         % (f2["rank"], f2["alpha"]))
    arms = {a for g in PLAN for a in g[3]} | set(ALPHA2)
    for r, a in arms:
        if not is_ref(r, a):
            K.FAMILIES.setdefault(family_of(r, a), {**f2, "targets": list(f2["targets"]),
                                                    "rank": r, "alpha": float(a)})


@dataclass(frozen=True)
class RSpec(J.FSpec):
    """An all-layer (or layer-subset) LoRA spec other than K's rank 8 / alpha 16."""

    rank: int = REF_RANK
    alpha: float | None = None       # None: 2 x rank

    def __post_init__(self):
        super().__post_init__()
        if self.kind != "F2":
            raise ValueError("RSpec is LoRA (F2) only")
        if is_ref(self.rank, self.lora_alpha):
            raise ValueError("rank 8 alpha 16 is K's F2: use factors_jobs.FSpec so its keys are shared")
        if self.rank not in RANKS:
            raise ValueError("rank %r not in %s" % (self.rank, RANKS))

    @property
    def lora_alpha(self) -> float:
        return alpha_of(self.rank) if self.alpha is None else float(self.alpha)

    @property
    def tag(self) -> str:
        return "%s@%s" % (family_of(self.rank, self.lora_alpha), self.locus)

    def nx_spec(self):
        from . import nextexp as N
        return N.Spec(family_of(self.rank, self.lora_alpha), "task", 0.0, self.lr,
                      lora_layers=self.lora_layers)


register_families()


def rank_spec(rank: int, lr: float, alpha: float | None = None, steps: int = EXAMPLES) -> J.FSpec:
    """All-layer LoRA at `rank` (alpha default 2r), batch size 1. K's r8/a16 is a plain FSpec."""
    a = alpha_of(rank) if alpha is None else float(alpha)
    if is_ref(rank, a):
        return J.FSpec("F2", lr, steps=steps)
    return RSpec("F2", lr, steps=steps, rank=rank, alpha=None if a == alpha_of(rank) else a)


def spec_rank(spec: J.FSpec) -> int:
    return getattr(spec, "rank", REF_RANK)


def spec_alpha(spec: J.FSpec) -> float:
    return spec.lora_alpha if isinstance(spec, RSpec) else REF_ALPHA


@dataclass(frozen=True)
class RCell:
    """One cell of the rank study (the fields fx_cells and the report read)."""

    level: str                        # "<model>.r<rank>" or "<model>.r<rank>a<alpha>"
    name: str                         # "<level>.lr<lr>"
    model: str
    spec: J.FSpec
    rank: int
    alpha: float
    lr: float
    seeds: tuple                      # the seeds PLAN runs this cell at
    study: str = STUDY

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


def level_name(model: str, rank: int, alpha: float | None = None) -> str:
    a = alpha_of(rank) if alpha is None else float(alpha)
    return "%s.r%d" % (model, rank) if a == alpha_of(rank) else "%s.r%da%g" % (model, rank, a)


def cells(models=MODELS) -> list:
    out = []
    for m, lr, seeds, arms in PLAN:
        if m not in models:
            continue
        for r, a in arms:
            lv = level_name(m, r, a)
            out.append(RCell(lv, "%s.lr%s" % (lv, J.lr_s(lr)), m, rank_spec(r, lr, a), r, float(a),
                             lr, seeds))
    return out


def jobs(seeds=SEEDS_ALL, models=MODELS, names=None) -> list:
    """PLAN group by group (priority order; the base cells of a model before its first group),
    each group seed-major: the trainings of a seed, then their T evaluations. Duplicate keys
    appear once. `names` restricts to those cells."""
    out, seen = [], set()

    def add(j):
        if j.key not in seen:
            seen.add(j.key)
            out.append(j)
    for m, lr, _, _ in PLAN:
        cs = [c for c in cells((m,)) if c.lr == lr and m in models
              and (names is None or c.name in names)]
        if not cs:
            continue
        for pr in J.PROMPTS:
            add(J.FEval(m, None, pr, "A"))
        for s in seeds:
            trs = [J.FTrain(m, c.spec, s) for c in cs if s in c.seeds]
            for t in trs:
                add(t)
            for t in trs:
                for e in J.evals_of(t, PARTS):
                    add(e)
    return out


def cell_of(t: J.FTrain) -> RCell | None:
    for c in cells((t.model,)):
        if c.spec == t.spec:
            return c
    return None


# =========================================================================== paths
def shared_adapter(t: J.FTrain) -> str:
    return os.path.join(SHARED_OUT, t.model, "adapters", t.key + ".pt")


def shared_sidecar(t: J.FTrain) -> str:
    return os.path.join(SHARED_OUT, t.model, "adapters", t.key + ".json")


def shared_cell(e: J.FEval) -> str:
    return os.path.join(SHARED_OUT, e.model, "cells", e.key + ".json")


def train_is_shared(t: J.FTrain) -> bool:
    """A training K already ran (adapter and sidecar in runs_factors), while SHARE is on."""
    return SHARE and os.path.isfile(shared_adapter(t)) and os.path.isfile(shared_sidecar(t))


def eval_is_shared(e: J.FEval) -> bool:
    """K's stored cell exists and is used: base cells while SHARE_BASE, r8 cells while SHARE."""
    return (SHARE_BASE if e.train is None else SHARE) and os.path.isfile(shared_cell(e))


def is_shared(j) -> bool:
    return train_is_shared(j) if isinstance(j, J.FTrain) else eval_is_shared(j)


def split_shared(js: list) -> tuple:
    """(shared, new): the jobs K's tree already holds, and the ones this study runs."""
    sh = [j for j in js if is_shared(j)]
    keys = {j.key for j in sh}
    return sh, [j for j in js if j.key not in keys]


# =========================================================================== costs
# Priors: medians of K's F2@all rank-8 jobs in runs_factors/ledger.jsonl (non-smoke, 2026-10/11):
# 14 trainings and 28 T cells per model. No rank scaling is assumed (there is no GPU dry run;
# the first rank-32 job's ledger line gives the timing).
PRIOR_TRAIN_200 = {"qwen3b": 85.2, "sc2_3b": 58.5}            # seconds per 200 examples
PRIOR_EVAL_CELL = {"qwen3b": 156.2, "sc2_3b": 111.0}          # seconds per T cell (36 tasks)
MODEL_LOAD_SEC = J.MODEL_LOAD_SEC
RANK_FACTOR = {4: 1.0, 8: 1.0, 16: 1.05, 32: 1.15}            # guess, for the budget check only


class Costs:
    """Seconds per job from the priors (used by the runner's budget stop)."""

    source = "prior (K's r8 medians; rank factor guessed)"

    def sec(self, j) -> float:
        if isinstance(j, J.FTrain):
            return PRIOR_TRAIN_200[j.model] / 200 * j.spec.examples_seen * RANK_FACTOR[spec_rank(j.spec)]
        n = {"A": J.N_TASKS, "V": J.N_VAL, "T": J.N_TASKS - J.N_VAL}[j.part]
        f = 1.0 if j.train is None else RANK_FACTOR[spec_rank(j.train.spec)]
        return PRIOR_EVAL_CELL[j.model] / 36 * n * f

    def estimate(self, js: list) -> dict:
        tr = [j for j in js if isinstance(j, J.FTrain)]
        sec = sum(self.sec(j) for j in js) + MODEL_LOAD_SEC * len({j.model for j in js})
        return {"train": len(tr), "eval": len(js) - len(tr), "gpu_hours": round(sec / 3600, 2)}
