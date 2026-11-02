"""Cells, jobs, keys and costs of the round-3 factor studies (S4, S5). Torch-free.

Studies (task-only objective, lambda 0, everywhere):

  s4      dense learning rate. F1 rank-8 residual edit at each model's probe layer, lr
          S4_F1_LRS, on qwen3b / sc2_3b / granite3b / qwen7b; F2 all-layer LoRA, lr S4_F2_LRS,
          on qwen3b / sc2_3b. 200 steps. Test tasks (T), both prompts.
  diag    route test. F1 at the probe layer on qwen3b / sc2_3b, ONE 800-step run per (lr,
          seed) with snapshots at steps 100/200/400/800 (constant-lr Adam, same data order, so
          a snapshot equals a shorter run). Every snapshot on T, both prompts.
  s5      configuration factors on qwen3b / sc2_3b, validation (V) and test (T), both prompts:
          ref (F1 bs1), batch (bs 4/8 at 200 examples seen, lr x sqrt(b)), locus (F1 at
          probe-3 / probe+3 / last layer), lora_locus (all / probe only / last only),
          fullft_layer (every weight of one decoder layer: probe / last).
  fullft  gated pilot on Qwen2.5-Coder-1.5B-Instruct: full fine-tuning of every weight (8-bit
          Adam, fp32 master weights) with F1 at ~72% depth and all-layer LoRA as comparators.
  s6      probe-ranked layer selection on qwen3b / sc2_3b, V and T, both prompts: LoRA r8 on
          the top-k decoder layers by probe AUC (`probe_rank`, every layer probed) vs
          S6_DRAWS random k-sets (k in S6_RANDOM_KS), the last k layers where they differ from the
          top k (k in S6_LAST_KS), and all layers (runs_factors/DESIGN_s6.md).
  s7      single-layer sweep on qwen3b / sc2_3b, T only, both prompts: LoRA r8 on each decoder
          layer alone at S7_LR, one seed (runs_factors/DESIGN_s7.md).

Layer convention as in `nextexp`: a layer index is a DECODER layer; hidden-state index h is
the output of decoder layer h - 1. Job keys start with `fx__` (trainings) or `fx<part>__`
(evaluations, part A = all 66 tasks, V = first 30, T = last 36). Keys do not name the
study, so a training shared by two studies (s4 F1 at 1e-4 is s5's ref at 1e-4) runs once.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass

from . import config as K
from . import nextexp as N

SEEDS_ALL = (700, 701, 702)
SEEDS_DEFAULT = (700, 701)          # the third seed runs only when the parent's rule says so
STEPS = K.TRAIN_STEPS               # 200
PROMPTS = ("neutral", "directive")
N_VAL, N_TASKS = 30, 66             # the confirmatory split (confirm.N_VAL)

EXTRA_MODELS = {"qwen1p5b": {"hf": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "bs": 12, "n_layers": 28}}
N_LAYERS = {**N.N_LAYERS, "qwen1p5b": 28}

S4_MODELS = ("qwen3b", "sc2_3b", "granite3b", "qwen7b")
S4_F1_LRS = (3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3)
S4_F2_LRS = (3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3)          # LoRA 2e-3 dropped (board)
S4_F2_MODELS = ("qwen3b", "sc2_3b")
S5_MODELS = ("qwen3b", "sc2_3b")
DIAG_LRS = (2.5e-4, 5e-4, 1e-3, 2e-3)
DIAG_STEPS, DIAG_CKPTS = 800, (100, 200, 400, 800)
NORM_EVERY = 20                     # edit-norm trajectory interval (steps)
S5_LRS = (1e-4, 3e-4, 1e-3)
S5_BATCH = (4, 8)
S5_EXAMPLES = 200                   # examples seen, matched across batch sizes
LAYER_LRS = (3e-6, 1e-5, 3e-5, 1e-4)
FULL_MODEL = "qwen1p5b"
FULL_LRS = LAYER_LRS
S6_MODELS = S5_MODELS
S6_KS = (1, 3, 5, 10, 15)           # top-k / random-k LoRA layer sets; k = all is s5's F2@all
S6_DRAWS = 3                        # random layer sets per k
S6_RANDOM_KS = (1, 3, 5, 10)        # board: no random draws at k = 15 (half overlap with top-15)
S6_LAST_KS = (1, 3, 5)              # board: last-k (depth-matched) arm where it differs from top-k
S6_LRS = (3e-4, 1e-3)               # LoRA on a layer subset; selection on V, scored on T
S6_DRAW_SEED = 20261031
S7_MODELS = S5_MODELS
S7_LR = 3e-4                        # the lr s6 selected for most layer sets; no selection in s7
PARTS = {"s4": ("T",), "diag": ("T",), "s5": ("V", "T"), "fullft": ("V", "T"), "s6": ("V", "T"),
         "s7": ("T",)}
STUDIES = ("s4", "diag", "s5", "fullft", "s6", "s7")
KINDS = ("F1", "F2", "layer", "full")


def read_layer(model: str) -> int:
    """The probe layer (decoder index) of a probed model; ~72% depth for the 1.5B pilot."""
    if model in N.PROBE_HIDDEN:
        return N.read_layer_of(model)
    return int(round(N.DEPTH_REL * N_LAYERS[model])) - 1


def last_layer(model: str) -> int:
    return N_LAYERS[model] - 1


def model_bs(model: str) -> int:
    return K.MODELS[model]["bs"] if model in K.MODELS else EXTRA_MODELS[model]["bs"]


def model_hf(model: str) -> str:
    return K.MODELS[model]["hf"] if model in K.MODELS else EXTRA_MODELS[model]["hf"]


def lr_s(lr: float) -> str:
    return "%g" % lr


def scaled_lr(lr: float, b: int) -> float:
    """lr x sqrt(b), rounded to 6 significant digits so the key states the lr actually used."""
    return float("%.6g" % (lr * math.sqrt(b)))


# =========================================================================== specs
@dataclass(frozen=True)
class FSpec:
    kind: str                         # "F1" residual r8 / "F2" LoRA r8 / "layer" / "full"
    lr: float
    layer: int | None = None          # F1: edited decoder layer; layer: trained decoder layer
    lora_layers: tuple | None = None  # F2: decoder layers with LoRA (None = all)
    bs: int = 1                       # examples per optimizer step (gradient accumulation)
    steps: int = STEPS                # optimizer steps
    ckpts: tuple = ()                 # steps at which the state is snapshotted

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError("unknown kind %r" % self.kind)
        if self.kind in ("F1", "layer") and self.layer is None:
            raise ValueError("%s needs a layer" % self.kind)
        if self.kind in ("F2", "full") and self.layer is not None:
            raise ValueError("%s takes no single layer" % self.kind)
        if self.kind != "F2" and self.lora_layers is not None:
            raise ValueError("lora_layers applies to F2 only")
        if self.ckpts and (max(self.ckpts) != self.steps or list(self.ckpts) != sorted(self.ckpts)):
            raise ValueError("ckpts must be ascending and end at steps")

    @property
    def locus(self) -> str:
        if self.kind in ("F1", "layer"):
            return "L%d" % self.layer
        if self.kind == "F2":
            return "all" if self.lora_layers is None else "L" + N._compact(self.lora_layers)
        return "all"

    @property
    def tag(self) -> str:
        return "%s@%s" % (self.kind, self.locus)

    @property
    def examples_seen(self) -> int:
        return self.bs * self.steps

    def nx_spec(self) -> N.Spec:
        """The equivalent nextexp spec (F1 / F2 only), so interventions are built by the same
        code as every earlier exploratory and confirmatory run."""
        if self.kind == "F1":
            return N.Spec("F1", "task", 0.0, self.lr, edit_layer=self.layer)
        if self.kind == "F2":
            return N.Spec("F2", "task", 0.0, self.lr, lora_layers=self.lora_layers)
        raise ValueError("%s has no nextexp spec" % self.kind)


@dataclass(frozen=True)
class Cell:
    study: str
    level: str                        # e.g. "F1", "batch", "locus", "fullft_layer"
    name: str
    model: str
    spec: FSpec
    lr_ref: float | None = None       # batch level: the batch-size-1 lr it was scaled from


@dataclass(frozen=True)
class FTrain:
    model: str
    spec: FSpec
    seed: int

    @property
    def key(self) -> str:
        s = self.spec
        ck = "ck" + ".".join(str(c) for c in s.ckpts) if s.ckpts else ""
        return "fx__%s__%s__bs%d__st%d%s__lr%s__s%d" % (self.model, s.tag, s.bs, s.steps, ck,
                                                       lr_s(s.lr), self.seed)


@dataclass(frozen=True)
class FEval:
    model: str
    train: FTrain | None              # None: the un-intervened base model
    prompt: str
    part: str                         # "A" / "V" / "T"
    at: int | None = None             # a snapshot step of train (diag)

    @property
    def arm(self) -> str:
        if self.train is None:
            return "base-%s" % self.model
        return self.train.key + ("__at%d" % self.at if self.at is not None else "")

    @property
    def key(self) -> str:
        return "fx%s__%s__%s" % (self.part, self.arm, self.prompt)

    @property
    def kind(self) -> str:
        return "base" if self.train is None else self.train.spec.kind


# =========================================================================== cells
def _s4_cells() -> list:
    out = []
    for m in S4_MODELS:
        L = read_layer(m)
        out += [Cell("s4", "F1", "s4.%s.F1.lr%s" % (m, lr_s(lr)), m, FSpec("F1", lr, layer=L))
                for lr in S4_F1_LRS]
        if m in S4_F2_MODELS:
            out += [Cell("s4", "F2", "s4.%s.F2.lr%s" % (m, lr_s(lr)), m, FSpec("F2", lr))
                    for lr in S4_F2_LRS]
    return out


def _diag_cells() -> list:
    return [Cell("diag", "F1_800", "diag.%s.lr%s" % (m, lr_s(lr)), m,
                 FSpec("F1", lr, layer=read_layer(m), steps=DIAG_STEPS, ckpts=DIAG_CKPTS))
            for m in S5_MODELS for lr in DIAG_LRS]


def _s5_model_cells(m: str) -> list:
    L, last = read_layer(m), last_layer(m)
    c = [Cell("s5", "ref", "s5.%s.ref.lr%s" % (m, lr_s(lr)), m, FSpec("F1", lr, layer=L))
         for lr in S5_LRS]
    for b in S5_BATCH:
        for lr in S5_LRS:
            c.append(Cell("s5", "batch", "s5.%s.bs%d.lr%s" % (m, b, lr_s(lr)), m,
                          FSpec("F1", scaled_lr(lr, b), layer=L, bs=b, steps=S5_EXAMPLES // b),
                          lr_ref=lr))
    for where, lay in (("probe-3", L - 3), ("probe+3", L + 3), ("last", last)):
        c += [Cell("s5", "locus", "s5.%s.F1@%s.lr%s" % (m, where, lr_s(lr)), m,
                   FSpec("F1", lr, layer=lay)) for lr in S5_LRS]
    for where, lays in (("all", None), ("probe", (L,)), ("last", (last,))):
        c += [Cell("s5", "lora_locus", "s5.%s.F2@%s.lr%s" % (m, where, lr_s(lr)), m,
                   FSpec("F2", lr, lora_layers=lays)) for lr in S5_LRS]
    for where, lay in (("probe", L), ("last", last)):
        c += [Cell("s5", "fullft_layer", "s5.%s.layer@%s.lr%s" % (m, where, lr_s(lr)), m,
                   FSpec("layer", lr, layer=lay)) for lr in LAYER_LRS]
    return c


def _fullft_cells() -> list:
    m = FULL_MODEL
    c = [Cell("fullft", "full", "fullft.%s.full.lr%s" % (m, lr_s(lr)), m, FSpec("full", lr))
         for lr in FULL_LRS]
    c += [Cell("fullft", "F1", "fullft.%s.F1.lr%s" % (m, lr_s(lr)), m,
               FSpec("F1", lr, layer=read_layer(m))) for lr in S5_LRS]
    c += [Cell("fullft", "F2", "fullft.%s.F2.lr%s" % (m, lr_s(lr)), m, FSpec("F2", lr))
          for lr in S5_LRS]
    return c


def cells(study: str) -> list:
    if study == "s4":
        return _s4_cells()
    if study == "diag":
        return _diag_cells()
    if study == "s5":
        return [c for m in S5_MODELS for c in _s5_model_cells(m)]
    if study == "fullft":
        return _fullft_cells()
    if study == "s6":
        return [c for m in S6_MODELS for c in _s6_model_cells(m)]
    if study == "s7":
        return [Cell("s7", "single", "s7.%s.L%d.lr%s" % (m, d, lr_s(S7_LR)), m,
                     FSpec("F2", S7_LR, lora_layers=(d,)))
                for m in S7_MODELS for d in range(N_LAYERS[m])]
    raise ValueError("unknown study %r" % study)


def random_layers(model: str, k: int, draw: int) -> tuple:
    """Draw `draw` of k decoder layers, uniform without replacement, fixed by S6_DRAW_SEED."""
    import random
    rng = random.Random(S6_DRAW_SEED + 1000 * k + draw)
    return tuple(sorted(rng.sample(range(N_LAYERS[model]), k)))


def _s6_model_cells(m: str) -> list:
    """Top-k decoder layers by probe AUC (`probe_rank`) vs S6_DRAWS random k-sets, LoRA r8,
    plus all layers (shared with s5's F2@all at the lrs both use)."""
    from .probe_rank import load_ranking
    rank = load_ranking(m)
    c = []
    for k in S6_KS:
        top = tuple(sorted(rank[:k]))
        sets = [("top%d" % k, "top", top)]
        last = tuple(range(N_LAYERS[m] - k, N_LAYERS[m]))
        if k in S6_LAST_KS and last != top:      # depth-matched control, only where it differs
            sets.append(("last%d" % k, "last", last))
        if k in S6_RANDOM_KS:
            sets += [("rand%dd%d" % (k, d), "random", random_layers(m, k, d))
                     for d in range(S6_DRAWS)]
        for name, level, lays in sets:
            c += [Cell("s6", level, "s6.%s.%s.lr%s" % (m, name, lr_s(lr)), m,
                       FSpec("F2", lr, lora_layers=lays)) for lr in S6_LRS]
    c += [Cell("s6", "all", "s6.%s.all.lr%s" % (m, lr_s(lr)), m, FSpec("F2", lr))
          for lr in S6_LRS]
    return c


def parse_seeds(text: str | None) -> tuple:
    """'700,701' -> (700, 701). Only the frozen seeds 700-702 are accepted."""
    if not text:
        return SEEDS_DEFAULT
    seeds = tuple(int(x) for x in text.replace(" ", ",").split(",") if x)
    bad = [s for s in seeds if s not in SEEDS_ALL]
    if bad or not seeds:
        raise SystemExit("REFUSING: seeds %s; the factor studies use %s" % (bad or text, SEEDS_ALL))
    return seeds


def evals_of(t: FTrain, parts) -> list:
    ats = t.spec.ckpts or (None,)
    return [FEval(t.model, t, pr, part, at) for at in ats for part in parts for pr in PROMPTS]


def jobs(study: str, seeds=SEEDS_DEFAULT, models=None, names=None) -> list:
    """Model by model (one load each), base cells first, then seed-major: the trainings of
    seed s, then their evaluations. Duplicate keys (shared trainings) appear once. `names`
    restricts to those cell names (the third-seed rule's cells)."""
    cs = [c for c in cells(study) if (models is None or c.model in models)
          and (names is None or c.name in names)]
    parts = PARTS[study]
    out, seen = [], set()

    def add(j):
        if j.key not in seen:
            seen.add(j.key)
            out.append(j)
    for m in dict.fromkeys(c.model for c in cs):
        for pr in PROMPTS:
            add(FEval(m, None, pr, "A"))
        mc = [c for c in cs if c.model == m]
        for s in seeds:
            trs = [FTrain(m, c.spec, s) for c in mc]
            for t in trs:
                add(t)
            for t in trs:
                for e in evals_of(t, parts):
                    add(e)
    return out


def cell_of(study: str, t: FTrain) -> Cell | None:
    for c in cells(study):
        if c.model == t.model and c.spec == t.spec:
            return c
    return None


# =========================================================================== costs
# Priors, seconds on the RTX 3090, from the medians of runs_confirm/ledger.jsonl (2026-10):
# training = median 200-step run / 200 (per example seen); evaluation = median T cell / 36
# (per task, F1/F2) and median base A cell / 66. "layer" and every qwen1p5b entry are
# guesses (marked "guess") until a GPU smoke measures them; the dry run says which is which.
PRIOR_TRAIN = {("qwen3b", "F1"): 21.2 / 200, ("qwen3b", "F2"): 71.9 / 200,
               ("sc2_3b", "F1"): 18.95 / 200, ("sc2_3b", "F2"): 51.8 / 200,
               ("granite3b", "F1"): 43.0 / 200, ("granite3b", "F2"): 119.35 / 200,
               ("qwen7b", "F1"): 40.0 / 200, ("qwen7b", "F2"): 81.3 / 200}
PRIOR_EVAL = {("qwen3b", "F1"): 77.3 / 36, ("qwen3b", "F2"): 141.1 / 36,
              ("sc2_3b", "F1"): 54.1 / 36, ("sc2_3b", "F2"): 106.15 / 36,
              ("granite3b", "F1"): 308.15 / 36, ("granite3b", "F2"): 467.75 / 36,
              ("qwen7b", "F1"): 120.35 / 36, ("qwen7b", "F2"): 243.25 / 36,
              ("qwen3b", "base"): 226.95 / 66, ("sc2_3b", "base"): 101.55 / 66,
              ("granite3b", "base"): 238.4 / 66, ("qwen7b", "base"): 192.55 / 66}
GUESS_TRAIN = {"layer": 2.0, "full": 4.0}       # x the model's F1 rate
GUESS_EVAL = {"layer": 1.0, "full": 1.0}        # x the model's F1 rate
GUESS_1P5B = 0.6                                # qwen1p5b vs qwen3b
DIAG_POINT_SEC = 10.0                           # edit-output norm over the training examples
MODEL_LOAD_SEC = 90.0                           # load + bench gate + oracle floor, per model


def _rate(table: dict, measured: dict, model: str, kind: str, guess: dict) -> tuple:
    key = "%s|%s" % (model, kind)
    if key in measured:
        return measured[key], "measured"
    if (model, kind) in table:
        return table[(model, kind)], "prior"
    if model == FULL_MODEL:
        r, _ = _rate(table, measured, "qwen3b", kind, guess)
        return r * GUESS_1P5B, "guess"
    r, _ = _rate(table, measured, model, "F1", guess)
    return r * guess.get(kind, 1.0), "guess"


class Costs:
    """Seconds per job, from measured GPU-smoke rates where present, else the priors."""

    def __init__(self, measured: dict | None = None):
        m = measured or {}
        self.train = m.get("train_sec_per_example", {})
        self.eval = m.get("eval_sec_per_task", {})
        self.point = m.get("diag_point_sec", {})
        self.sources: dict = {}

    def train_sec(self, t: FTrain) -> float:
        r, src = _rate(PRIOR_TRAIN, self.train, t.model, t.spec.kind, GUESS_TRAIN)
        self.sources["train %s|%s" % (t.model, t.spec.kind)] = src
        pts = len(set(t.spec.ckpts) | {t.spec.steps}) if t.spec.kind == "F1" else 0
        pt = self.point.get(t.model, DIAG_POINT_SEC)
        return r * t.spec.examples_seen + pts * pt

    def eval_sec(self, e: FEval) -> float:
        r, src = _rate(PRIOR_EVAL, self.eval, e.model, e.kind, GUESS_EVAL)
        self.sources["eval %s|%s" % (e.model, e.kind)] = src
        n = {"A": N_TASKS, "V": N_VAL, "T": N_TASKS - N_VAL}[e.part]
        return r * n

    def sec(self, j) -> float:
        return self.train_sec(j) if isinstance(j, FTrain) else self.eval_sec(j)

    def estimate(self, js: list) -> dict:
        tr = [j for j in js if isinstance(j, FTrain)]
        models = len({j.model for j in js})
        sec = sum(self.sec(j) for j in js) + MODEL_LOAD_SEC * models
        return {"train": len(tr), "eval": len(js) - len(tr), "gpu_hours": round(sec / 3600, 2)}


def load_measured(out: str) -> dict:
    """Merge every <out>/costs/costs_*.json in name (time) order; later files win."""
    d = os.path.join(out, "costs")
    merged: dict = {}
    if not os.path.isdir(d):
        return merged
    for f in sorted(os.listdir(d)):
        if f.startswith("costs_") and f.endswith(".json"):
            with open(os.path.join(d, f), encoding="utf-8") as fh:
                obj = json.load(fh)
            for k, v in obj.items():
                if isinstance(v, dict):
                    merged.setdefault(k, {}).update(v)
    return merged


def spec_dict(spec: FSpec) -> dict:
    return asdict(spec)
