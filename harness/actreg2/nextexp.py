"""EXPLORATORY follow-up queue for paper 2: learning rate, real data, and edit locus.

    python -m actreg2.nextexp --dry-run                 # cells, job counts, GPU-hours
    python -m actreg2.nextexp --contamination           # CPU only: real corpus vs bench v3
    python -m actreg2.nextexp --priority 1 --max-hours 8
    python -m actreg2.nextexp --status
    python -m actreg2.nextexp --report                  # writes <OUT>/NEXT_RESULTS.md

NOTHING here is part of the registered confirmatory design (blocks 1-4, the pilot, the
freeze, `actreg2.analysis`). It reads the frozen design (tau, F2 loss scale) but never
writes it, uses seeds 200-211 (disjoint from every pilot, calibration and confirmatory
seed), prefixes every job key with `nx__`, and writes to its own tree: ACTREG2_OUT if set,
else `<repo>/runs_next`. It refuses any output directory named `runs` (the confirmatory
tree).

Three open explanations of "plain F1 collapses, plain F2 does not" (F1: residual edit at
the probe layer 25, lr 1e-3; F2: all-layer LoRA, lr 3e-4):

  priority 1  learning rate      D1/D2: F2 at lr 1e-3 (task; probe at lambda 0.3 and 3)
                                 D3: F1 at lr 3e-4; REF1: F1 at lr 1e-3 (paired reference)
  priority 2  real data          R1-R4: F1/F2 task vs probe on the 170 real Extract-Class
                                 pairs (contamination-filtered against bench v3)
  priority 3  locus              L1: F1 task edit at layer 5/15/35; L2: F1 probe edit at
                                 layer 5/15/25 (L_align still read at layer 25 with the
                                 frozen probe); L3: LoRA on {25}, {5}, {20..30};
                                 REF2: all-layer F2 task at lr 3e-4 (paired reference)
  priority 4  E2 (RQ2/RQ4)       qwen7b, sc2_3b, granite3b: F1 edit at the model's probe
                                 locus, task-only at lr {3e-4, 1e-3} and probe lambda
                                 {1, 3, 10} x lr {3e-4, 1e-3}; seeds 300-304; plus BASE
  priority 5  E3 (RQ3/RQ4)       depth: F1 edit at ~72% relative depth (qwen7b, sc2_3b),
                                 L_align still read at the probe locus; multi-layer: three
                                 rank-8 edits (qwen3b {16,21,26}, qwen7b {14,20,26},
                                 sc2_3b {16,22,26}, hidden-state indices); task-only and
                                 probe lambda 3, lr 1e-3; seeds 300-304

Layer convention. A probe's `l_star` is a hidden-state index; hidden index h is the OUTPUT
of decoder layer h - 1 (`modeling.Probe.layer = l_star - 1`). Specs, keys and hooks use the
decoder-layer index (`F1@L25` = an edit on the output of decoder layer 25 = hidden index
26); sidecars also record the hidden indices.

Every trained cell is evaluated on bench v3 under the neutral and the directive prompt with
the confirmatory decoding and scoring. Jobs within a priority run seed-major, so a stopped
queue leaves every cell of that priority within one seed of the others.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import time
import tokenize
from dataclasses import asdict, dataclass

import numpy as np

from . import config as K
from . import design as D
from . import run as R
from . import store as S

MODEL = K.PRIMARY_MODEL
SEEDS = list(range(200, 212))               # 12 runs per cell, disjoint from all others
READ_LAYER = 25                             # qwen3b probe layer (l* = 26); asserted at load
COLLAPSE_PASS = 0.30                        # "collapsed" run: neutral bench pass < 0.30
JACCARD_MAX = 0.8                           # contamination: normalized-token Jaccard
DEFAULT_OUT = os.path.join(K.REPO, "runs_next")
REAL_PARQUET = os.path.join(K.ASSETS, "real", "corpus_real_170pairs.parquet")
PROV_NEXT = os.path.join(K.ASSETS, "PROVENANCE_NEXT.json")
REAL_OVERRIDE = None                        # tests: path of a toy parquet (no hash check)
SMOKE_REAL = 6

# Priorities 4-5 (E2/E3): other models, 5 runs per cell at seeds disjoint from all others.
SEEDS_E = list(range(300, 305))
PROBE_HIDDEN = {"qwen3b": 26, "qwen7b": 26, "sc2_3b": 26, "granite3b": 16}   # probe l_star
N_LAYERS = {"qwen3b": 36, "qwen7b": 28, "sc2_3b": 30, "granite3b": 32}      # asserted at load
DEPTH_REL = 0.72                            # qwen3b's probe depth (hidden 26 of 36)
E2_MODELS = ("qwen7b", "sc2_3b", "granite3b")
E2_LAMS = (1.0, 3.0, 10.0)
E2_LRS = (3e-4, 1e-3)
E3_DEPTH_MODELS = ("qwen7b", "sc2_3b")
E3_MULTI_HIDDEN = {"qwen3b": (16, 21, 26), "qwen7b": (14, 20, 26), "sc2_3b": (16, 22, 26)}
E3_LAM, E3_LR = 3.0, 1e-3
BUDGET_GPU_H = {4: 20.0, 5: 10.0}            # targets; the dry run flags an overrun
PRIORITIES = {1, 2, 3, 4, 5}


def hidden_to_layer(h: int) -> int:
    """Hidden-state index h is the output of decoder layer h - 1 (as modeling.Probe)."""
    return int(h) - 1


def read_layer_of(model: str) -> int:
    return hidden_to_layer(PROBE_HIDDEN[model])


def depth_hidden(model: str) -> int:
    """The hidden index at ~72% relative depth: round(0.72 * num_layers)."""
    return int(round(DEPTH_REL * N_LAYERS[model]))


def _lr_s(lr: float) -> str:
    return {3e-4: "3e-4", 1e-3: "1e-3"}.get(lr, "%g" % lr)


# GPU timing (RTX 3090, observed in the confirmatory queue): F2 training about 80 s, an F1
# bench cell about 165 s, an F2 bench cell about 1.4x that. F1 training keeps design.py's
# 0.5 min. Any LoRA (all layers or a subset) is costed as F2, conservatively. Real-corpus
# pairs are about 2.9x longer in characters than the synthetic ones; capped by the
# 1024-token budget, training is costed at 2.5x.
SEC_TRAIN = {"F1": 30.0, "F2": 80.0}
SEC_EVAL = {"F1": 165.0, "F2": 165.0 * 1.4, "base": 165.0}
REAL_TRAIN_FACTOR = 2.5


# =========================================================================== cells & jobs
@dataclass(frozen=True)
class Spec:
    family: str                       # "F1" residual edit rank 8 / "F2" LoRA rank 8
    objective: str                    # "task" / "probe"
    lam: float
    lr: float
    edit_layer: int | None = None     # F1: decoder layer whose output is edited
    lora_layers: tuple | None = None  # F2: decoder layers that get LoRA (None = all)
    corpus: str = "syn"               # "syn" (90 synthetic pairs) / "real" (170 real pairs)
    edit_layers: tuple | None = None  # F1 multi-edit: >= 2 decoder layers, each its own A, B

    @property
    def gate(self):
        return "sel" if self.objective in ("probe", "sham") else None

    @property
    def locus(self) -> str:
        if self.family == "F1":
            if self.edit_layers is not None:
                return "L" + ".".join(str(int(x)) for x in sorted(self.edit_layers))
            return "L%d" % self.edit_layer
        if self.lora_layers is None:
            return "all"
        return _compact(self.lora_layers)

    @property
    def tag(self) -> str:
        return "%s@%s" % (self.family, self.locus)


def _compact(layers) -> str:
    """(20, 21, ..., 30) -> '20-30'; (5,) -> '5'; (1, 3) -> '1.3'."""
    ls = sorted(int(x) for x in layers)
    if len(ls) > 2 and ls == list(range(ls[0], ls[-1] + 1)):
        return "%d-%d" % (ls[0], ls[-1])
    return ".".join(str(x) for x in ls)


@dataclass(frozen=True)
class Cell:
    name: str
    priority: int
    spec: Spec | None                 # None: the un-intervened base model
    desc: str
    model: str = MODEL


@dataclass(frozen=True)
class XTrain:
    model: str
    spec: Spec
    seed: int
    cell: str = ""

    @property
    def key(self) -> str:
        s = self.spec
        return "nx__%s__%s__%s__%s__%s__lam%g__lr%g__s%d" % (
            self.model, s.tag, s.corpus, s.objective, s.gate or "nogate", s.lam, s.lr, self.seed)

    def minutes(self) -> float:
        f = REAL_TRAIN_FACTOR if self.spec.corpus.startswith("real") else 1.0
        return SEC_TRAIN[self.spec.family] * f * D.SIZE_FACTOR[self.model] / 60.0


@dataclass(frozen=True)
class XEval:
    model: str
    arm: str                          # "base" or an XTrain key
    prompt: str                       # "neutral" / "directive"
    spec: Spec | None = None
    cell: str = ""

    @property
    def key(self) -> str:
        if self.arm == "base" and self.model != MODEL:
            # model-qualified, so base cells of different models never share a key
            return "nxbench__base-%s__%s" % (self.model, self.prompt)
        return "nxbench__%s__%s" % (self.arm, self.prompt)

    def minutes(self) -> float:
        fam = "base" if self.spec is None else self.spec.family
        return SEC_EVAL[fam] * D.SIZE_FACTOR[self.model] / 60.0


def all_cells() -> list:
    """The exploratory cells, in priority order. Lambdas: F1 3 (paper 1's), F2 0.3 (the
    frozen lambda*) and 3; gate 0.19 at the frozen tau."""
    f1, f2 = K.F1_LAMBDA, 0.3
    L = READ_LAYER
    c = [
        Cell("BASE", 1, None, "un-intervened model (reference for collapse)"),
        Cell("D1", 1, Spec("F2", "task", 0.0, 1e-3), "F2 all-layer LoRA, task-only, lr 1e-3"),
        Cell("D2a", 1, Spec("F2", "probe", f2, 1e-3), "F2 all-layer LoRA, probe lam 0.3, lr 1e-3"),
        Cell("D2b", 1, Spec("F2", "probe", 3.0, 1e-3), "F2 all-layer LoRA, probe lam 3, lr 1e-3"),
        Cell("D3", 1, Spec("F1", "task", 0.0, 3e-4, edit_layer=L), "F1 edit L25, task-only, lr 3e-4"),
        # added 2026-10-06 after E1: does alignment still help once the learning rate is lowered?
        Cell("D4", 1, Spec("F1", "probe", f1, 3e-4, edit_layer=L), "F1 edit L25, probe lam 3, lr 3e-4"),
        Cell("REF1", 1, Spec("F1", "task", 0.0, 1e-3, edit_layer=L),
             "F1 edit L25, task-only, lr 1e-3 (= L1 at L=25; paired reference for D3 and the locus cells)"),
        Cell("R1", 2, Spec("F1", "task", 0.0, 1e-3, edit_layer=L, corpus="real"),
             "REAL corpus: F1 edit L25, task-only, lr 1e-3"),
        Cell("R2", 2, Spec("F1", "probe", f1, 1e-3, edit_layer=L, corpus="real"),
             "REAL corpus: F1 edit L25, probe lam 3, lr 1e-3"),
        Cell("R3", 2, Spec("F2", "task", 0.0, 3e-4, corpus="real"),
             "REAL corpus: F2 all-layer LoRA, task-only, lr 3e-4"),
        Cell("R4", 2, Spec("F2", "probe", f2, 3e-4, corpus="real"),
             "REAL corpus: F2 all-layer LoRA, probe lam 0.3, lr 3e-4"),
        # added 2026-10-07: 42 of the 170 real targets are truncated by the 512-token target
        # budget, so R1-R4 partly train on unfinished classes; these cells use only the
        # pairs whose target and prompt both fit ("realfit")
        Cell("R1f", 2, Spec("F1", "task", 0.0, 1e-3, edit_layer=L, corpus="realfit"),
             "REAL corpus, untruncated pairs only: F1 edit L25, task-only, lr 1e-3"),
        Cell("R2f", 2, Spec("F1", "probe", f1, 1e-3, edit_layer=L, corpus="realfit"),
             "REAL corpus, untruncated pairs only: F1 edit L25, probe lam 3, lr 1e-3"),
        Cell("R3f", 2, Spec("F2", "task", 0.0, 3e-4, corpus="realfit"),
             "REAL corpus, untruncated pairs only: F2 all-layer LoRA, task-only, lr 3e-4"),
        Cell("R4f", 2, Spec("F2", "probe", f2, 3e-4, corpus="realfit"),
             "REAL corpus, untruncated pairs only: F2 all-layer LoRA, probe lam 0.3, lr 3e-4"),
    ]
    for lay in (5, 15, 35):
        c.append(Cell("L1@%d" % lay, 3, Spec("F1", "task", 0.0, 1e-3, edit_layer=lay),
                      "F1-type edit at layer %d, task-only, lr 1e-3" % lay))
    for lay in (5, 15, 25):
        c.append(Cell("L2@%d" % lay, 3, Spec("F1", "probe", f1, 1e-3, edit_layer=lay),
                      "F1-type edit at layer %d, probe lam 3 (L_align read at L25), lr 1e-3" % lay))
    for name, lays in (("L3@25", (25,)), ("L3@5", (5,)), ("L3@20-30", tuple(range(20, 31)))):
        c.append(Cell(name, 3, Spec("F2", "task", 0.0, 3e-4, lora_layers=lays),
                      "LoRA on layers {%s} only, task-only, lr 3e-4" % _compact(lays)))
    c.append(Cell("REF2", 3, Spec("F2", "task", 0.0, 3e-4),
                  "F2 all-layer LoRA, task-only, lr 3e-4 (= core F2 task-only; paired reference)"))
    return c + e2_cells() + e3_cells()


def e2_name(model: str, lam: float, lr: float) -> str:
    return "E2.%s.%s.lr%s" % (model, "T" if lam == 0 else "P%g" % lam, _lr_s(lr))


def e2_cells() -> list:
    """Priority 4 (E2, RQ2/RQ4): per model, F1 edit at its probe locus, gate 0.19 at the
    model's frozen tau. Task-only at both lrs; probe at lambda {1, 3, 10} x both lrs."""
    out = []
    for m in E2_MODELS:
        L, h = read_layer_of(m), PROBE_HIDDEN[m]
        out.append(Cell("E2.%s.BASE" % m, 4, None, "%s un-intervened model" % m, m))
        for lr in E2_LRS:
            out.append(Cell(e2_name(m, 0.0, lr), 4, Spec("F1", "task", 0.0, lr, edit_layer=L),
                            "%s F1 edit at hidden %d (layer %d), task-only, lr %s"
                            % (m, h, L, _lr_s(lr)), m))
        for lam in E2_LAMS:
            for lr in E2_LRS:
                out.append(Cell(e2_name(m, lam, lr), 4,
                                Spec("F1", "probe", lam, lr, edit_layer=L),
                                "%s F1 edit at hidden %d (layer %d), probe lam %g, lr %s"
                                % (m, h, L, lam, _lr_s(lr)), m))
    return out


def e3_name(kind: str, model: str, objective: str) -> str:
    return "E3%s.%s.%s" % (kind, model, "T" if objective == "task" else "P%g" % E3_LAM)


def _objs():
    return (("task", 0.0), ("probe", E3_LAM))


def _objdesc(lam: float) -> str:
    return "task-only" if lam == 0 else "probe lam %g" % lam


def e3_cells() -> list:
    """Priority 5 (E3, RQ3/RQ4). L_align is always read at the model's probe locus with the
    frozen probe and frozen tau.
      E3d  one F1 edit at ~72% relative depth (qwen7b hidden 20, sc2_3b hidden 22)
      E3m  three rank-8 F1 edits (summed; each its own A, B) at E3_MULTI_HIDDEN
      E3r  qwen3b single edit at its probe locus at seeds 300-304: the paired reference for
           E3m.qwen3b (the qwen7b / sc2_3b references are the priority-4 cells)"""
    out = []
    for m in E3_DEPTH_MODELS:
        h = depth_hidden(m)
        L = hidden_to_layer(h)
        for obj, lam in _objs():
            out.append(Cell(e3_name("d", m, obj), 5, Spec("F1", obj, lam, E3_LR, edit_layer=L),
                            "%s F1 edit at hidden %d (layer %d; round(%.2f x %d layers)), %s, "
                            "L_align at hidden %d, lr 1e-3" % (m, h, L, DEPTH_REL, N_LAYERS[m],
                                                              _objdesc(lam), PROBE_HIDDEN[m]), m))
    for m, hs in E3_MULTI_HIDDEN.items():
        lays = tuple(hidden_to_layer(h) for h in hs)
        for obj, lam in _objs():
            out.append(Cell(e3_name("m", m, obj), 5, Spec("F1", obj, lam, E3_LR, edit_layers=lays),
                            "%s three rank-8 edits at hidden {%s} (layers {%s}), %s, L_align at "
                            "hidden %d, lr 1e-3" % (m, ",".join(map(str, hs)),
                                                    ",".join(map(str, lays)), _objdesc(lam),
                                                    PROBE_HIDDEN[m]), m))
    m = MODEL
    for obj, lam in _objs():
        out.append(Cell(e3_name("r", m, obj), 5,
                        Spec("F1", obj, lam, E3_LR, edit_layer=read_layer_of(m)),
                        "%s F1 edit at the probe locus (hidden %d), %s, lr 1e-3 (paired "
                        "reference for E3m.%s)" % (m, PROBE_HIDDEN[m], _objdesc(lam), m), m))
    return out


def seeds_of(priority: int, nseeds=None) -> list:
    """The seeds of a priority (1-3: SEEDS 200-211; 4-5: SEEDS_E 300-304), optionally cut
    to the first n. nseeds: None, an int (every priority), or {priority: n}."""
    base = SEEDS if priority <= 3 else SEEDS_E
    n = nseeds.get(priority) if isinstance(nseeds, dict) else nseeds
    return list(base) if n is None else list(base)[:max(1, int(n))]


def parse_nseeds(text: str | None):
    """'6' -> 6 (every selected priority); '3:6' or '3:6,1:8' -> {3: 6, 1: 8}."""
    if not text:
        return None
    if ":" not in text:
        return int(text)
    out = {}
    for part in text.split(","):
        p, n = part.split(":")
        out[int(p)] = int(n)
    return out


def _want(priority):
    if priority is None:
        return None
    if isinstance(priority, int):
        return {priority}
    return {int(p) for p in priority}


def jobs(priority=None, nseeds=None) -> list:
    """Priority-ordered. Within a priority, model by model (in cell order, so one model load
    each), then seed-major (trainings of seed s, then its evals). priority: None (all), an
    int, or a collection of ints. nseeds: see seeds_of."""
    cells = all_cells()
    want = _want(priority)
    out = []
    for p in sorted({c.priority for c in cells}):
        if want is not None and p not in want:
            continue
        pc = [c for c in cells if c.priority == p]
        seeds = seeds_of(p, nseeds)
        for m in dict.fromkeys(c.model for c in pc):
            mc = [c for c in pc if c.model == m]
            for c in mc:
                if c.spec is None:
                    out += [XEval(m, "base", pr, None, c.name) for pr in ("neutral", "directive")]
            trained = [c for c in mc if c.spec is not None]
            for s in seeds:
                trs = [XTrain(m, c.spec, s, c.name) for c in trained]
                out += trs
                for t in trs:
                    out += [XEval(m, t.key, pr, t.spec, t.cell) for pr in ("neutral", "directive")]
    return out


def priority_of(job) -> int:
    return {c.name: c.priority for c in all_cells()}.get(job.cell, 0)


def estimate(js: list) -> dict:
    tr = [j for j in js if isinstance(j, XTrain)]
    ev = [j for j in js if isinstance(j, XEval)]
    return {"train": len(tr), "eval": len(ev),
            "gpu_hours": round(sum(j.minutes() for j in js) / 60.0, 1)}


# =========================================================================== storage
def adapter_path(t: XTrain) -> str:
    return os.path.join(S.mdir(t.model, "adapters"), t.key + ".pt")


def sidecar(t: XTrain) -> str:
    return adapter_path(t)[:-3] + ".json"


def cell_path(e: XEval) -> str:
    return os.path.join(S.mdir(e.model, "cells"), e.key + ".json")


def excluded_path(t: XTrain) -> str:
    return os.path.join(S.mdir(t.model, "excluded"), t.key + ".json")


def train_of(e: XEval) -> XTrain | None:
    if e.spec is None:
        return None
    seed = int(e.arm.rsplit("__s", 1)[1])
    return XTrain(e.model, e.spec, seed, e.cell)


def is_excluded(job) -> bool:
    t = job if isinstance(job, XTrain) else train_of(job)
    return t is not None and os.path.exists(excluded_path(t))


def done(job, frozen: dict | None = None) -> bool:
    if isinstance(job, XTrain):
        path = sidecar(job)
        if not (os.path.exists(path) and os.path.exists(adapter_path(job))):
            return False
    else:
        path = cell_path(job)
        if not os.path.exists(path):
            return False
    if not frozen:
        return True
    obj = S.read_json(path)
    return obj.get("meta", obj).get("frozen_sha") == S.sha(frozen)


def resolve_out() -> str:
    """ACTREG2_OUT if set, else <repo>/runs_next. Never the confirmatory `runs` tree."""
    out = os.environ.get("ACTREG2_OUT") or DEFAULT_OUT
    out = os.path.abspath(out)
    if os.path.basename(os.path.normpath(out)).lower() == "runs":
        raise SystemExit("REFUSING: output directory %s is a confirmatory `runs` tree; the "
                         "exploratory queue writes elsewhere (default %s)" % (out, DEFAULT_OUT))
    K.OUT = out
    return out


# =========================================================================== interventions
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _intervention_classes():
    import torch
    import torch.nn as nn
    from .families import Intervention, LoRALinear, ResidualEdit
    from .modeling import get_layers

    class LocusIntervention(Intervention):
        """Intervention with a free edit locus (residual families) or a LoRA layer subset.

        `layer` is always the READ layer: the probe layer whose output L_align sees, so
        `stash["h"]` keeps its meaning. With edit_layer == layer and lora_layers None it
        builds exactly the confirmatory intervention (same modules, same RNG draws)."""

        def __init__(self, model, family: str, layer: int, seed: int | None = None,
                     edit_layer: int | None = None, lora_layers=None, edit_layers=None):
            if family not in K.FAMILIES:
                raise ValueError("unknown family %r" % family)
            self.model, self.family, self.layer = model, family, int(layer)
            self.spec = K.FAMILIES[family]
            self.kind = self.spec["kind"]
            self.stash, self._handles, self._swapped = {}, [], []
            self.edit_layers, self.edits = None, {}
            n_layers = len(get_layers(model))
            dev = next(model.parameters()).device
            if seed is not None:
                torch.manual_seed(seed)
            if self.kind == "residual" and edit_layers is not None:
                # multi-edit: one independent rank-r edit per layer (own A, B), applied to
                # each layer's output; built in ascending layer order
                if lora_layers is not None or edit_layer is not None:
                    raise ValueError("edit_layers excludes edit_layer and lora_layers")
                els = tuple(sorted({int(x) for x in edit_layers}))
                if len(els) < 2 or len(els) != len(tuple(edit_layers)):
                    raise ValueError("edit_layers needs >= 2 distinct layers, got %s"
                                     % (tuple(edit_layers),))
                if min(els) < 0 or max(els) >= n_layers:
                    raise ValueError("edit layers %s outside 0..%d" % (els, n_layers - 1))
                self.edit_layers, self.edit_layer, self.lora_layers = els, None, None
                self.edits = {e: ResidualEdit(model.config.hidden_size,
                                              self.spec["rank"]).float().to(dev) for e in els}
                self.module, self.lora = None, {}
                return
            if edit_layers is not None:
                raise ValueError("edit_layers applies to residual families only")
            if self.kind == "residual":
                if lora_layers is not None:
                    raise ValueError("lora_layers applies to LoRA families only")
                self.edit_layer = self.layer if edit_layer is None else int(edit_layer)
                self.lora_layers = None
                if not 0 <= self.edit_layer < n_layers:
                    raise ValueError("edit layer %d outside 0..%d" % (self.edit_layer, n_layers - 1))
                self.module = ResidualEdit(model.config.hidden_size,
                                           self.spec["rank"]).float().to(dev)
                self.lora = {}
            else:
                if edit_layer is not None:
                    raise ValueError("edit_layer applies to residual families only")
                self.edit_layer = None
                self.lora_layers = (None if lora_layers is None
                                    else tuple(sorted({int(x) for x in lora_layers})))
                sel = set(range(n_layers)) if self.lora_layers is None else set(self.lora_layers)
                if not sel or min(sel) < 0 or max(sel) >= n_layers:
                    raise ValueError("LoRA layers %s outside 0..%d" % (sorted(sel), n_layers - 1))
                self.module = None
                self.lora = {}
                # "all attention and MLP projections": architectures whose MLP is c_fc/c_proj
                # (StarCoder2) have no gate/up/down_proj; their MLP projections are used
                leaves = {n.rsplit(".", 1)[-1] for n, m in model.named_modules()
                          if isinstance(m, nn.Linear) and _LAYER_RE.search(n)}
                targets = [t for t in self.spec["targets"] if t in leaves]
                if "gate_proj" not in leaves:
                    targets += [t for t in ("c_fc", "c_proj") if t in leaves]
                self.lora_targets = targets
                for name, mod in model.named_modules():
                    leaf = name.rsplit(".", 1)[-1]
                    if leaf not in targets or not isinstance(mod, nn.Linear):
                        continue
                    m = _LAYER_RE.search(name)
                    if m is None:
                        raise RuntimeError("cannot read the layer index of %s" % name)
                    if int(m.group(1)) in sel:
                        self.lora[name] = LoRALinear(mod, self.spec["rank"], self.spec["alpha"])
                want = len(targets) * len(sel)
                if len(targets) < 6:
                    raise RuntimeError("LoRA targets %s: attention or MLP projections missing" % targets)
                if len(self.lora) != want:
                    raise RuntimeError("LoRA wrapped %d modules, expected %d" % (len(self.lora), want))

        # -- multi-edit parameters (single-edit and LoRA defer to the base class) --------
        def parameters(self):
            if self.edit_layers is None:
                return super().parameters()
            return [p for e in self.edit_layers for p in self.edits[e].parameters()]

        def state(self) -> dict:
            if self.edit_layers is None:
                return super().state()
            return {"L%d" % e: {"A": self.edits[e].A.weight.detach().cpu(),
                                "B": self.edits[e].B.weight.detach().cpu()}
                    for e in self.edit_layers}

        def load(self, st: dict):
            if self.edit_layers is None:
                return super().load(st)
            if set(st) != {"L%d" % e for e in self.edit_layers}:
                raise ValueError("state has edits %s, intervention %s"
                                 % (sorted(st), self.edit_layers))
            with torch.no_grad():
                for e in self.edit_layers:
                    self.edits[e].A.weight.copy_(st["L%d" % e]["A"])
                    self.edits[e].B.weight.copy_(st["L%d" % e]["B"])
            return self

        def attach(self):
            if self._handles or self._swapped:
                return
            if self.kind != "residual":
                return super().attach()        # swap the selected modules, stash the read layer
            if self.edit_layers is not None:
                return self._attach_multi()
            layers = get_layers(self.model)
            same = self.edit_layer == self.layer

            def edit(m, i, o):
                h0 = o[0] if isinstance(o, tuple) else o
                h = self.module(h0.float())
                if same:
                    self.stash["h"] = h        # as in the confirmatory F1: the edited stream
                h = h.to(h0.dtype)
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            self._handles.append(layers[self.edit_layer].register_forward_hook(edit))
            if not same:
                def read(m, i, o):
                    h0 = o[0] if isinstance(o, tuple) else o
                    self.stash["h"] = h0.float()
                    return None
                self._handles.append(layers[self.layer].register_forward_hook(read))

        def _attach_multi(self):
            layers = get_layers(self.model)

            def make(mod, stash):
                def edit(m, i, o):
                    h0 = o[0] if isinstance(o, tuple) else o
                    h = mod(h0.float())
                    if stash:
                        self.stash["h"] = h    # an edit AT the read layer: the edited stream
                    h = h.to(h0.dtype)
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                return edit
            for e in self.edit_layers:
                self._handles.append(layers[e].register_forward_hook(
                    make(self.edits[e], e == self.layer)))
            if self.layer not in self.edit_layers:
                def read(m, i, o):
                    h0 = o[0] if isinstance(o, tuple) else o
                    self.stash["h"] = h0.float()
                    return None
                self._handles.append(layers[self.layer].register_forward_hook(read))

    return LocusIntervention


def make_intervention(model, spec: Spec, read_layer: int, seed: int | None = None):
    LI = _intervention_classes()
    if spec.family == "F1" and spec.edit_layers is not None:
        if spec.edit_layer is not None:
            raise ValueError("a spec takes edit_layer or edit_layers, not both")
        if spec.objective != "task" and max(spec.edit_layers) > read_layer:
            raise ValueError("an edit after the read layer gives L_align no gradient")
        return LI(model, "F1", read_layer, seed, edit_layers=spec.edit_layers)
    if spec.family == "F1":
        if spec.objective != "task" and spec.edit_layer > read_layer:
            raise ValueError("an edit after the read layer gives L_align no gradient")
        return LI(model, "F1", read_layer, seed, edit_layer=spec.edit_layer)
    return LI(model, spec.family, read_layer, seed, lora_layers=spec.lora_layers)


def save_iv(iv, path: str, meta: dict):
    import torch
    tmp = path + ".tmp"
    torch.save({"nextexp": True, "family": iv.family, "layer": iv.layer,
                "edit_layer": iv.edit_layer, "lora_layers": iv.lora_layers,
                "edit_layers": getattr(iv, "edit_layers", None),
                "state": iv.state(), "meta": meta}, tmp)
    os.replace(tmp, path)


def load_iv(model, path: str):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    LI = _intervention_classes()
    iv = LI(model, d["family"], d["layer"], edit_layer=d["edit_layer"],
            lora_layers=d["lora_layers"], edit_layers=d.get("edit_layers"))
    iv.load(d["state"])
    iv.meta = d.get("meta", {})
    return iv


# =========================================================================== real corpus
def verify_next_assets() -> dict:
    with open(PROV_NEXT, encoding="utf-8") as f:
        prov = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    bad = {}
    for rel, meta in prov.items():
        h = S.file_sha256(os.path.join(K.ASSETS, rel))
        if h != meta["sha256"]:
            bad[rel] = h
    if bad:
        raise SystemExit("REFUSING: exploratory assets differ from PROVENANCE_NEXT.json: %s"
                         % sorted(bad))
    return {"n_assets": len(prov), "ok": True}


def load_real_corpus(path: str | None = None) -> list:
    """Rows {pair_id, before_code, after_code, class_name}. The vendored file is hash-checked;
    an explicit path (tests) is not."""
    import pandas as pd
    if path is None:
        verify_next_assets()
        path = REAL_PARQUET
    df = pd.read_parquet(path)
    for col in ("before_code", "after_code"):
        if col not in df.columns:
            raise SystemExit("real corpus %s lacks column %s" % (path, col))
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        meta = {}
        if "meta" in df.columns and isinstance(r["meta"], str):
            try:
                meta = json.loads(r["meta"])
            except ValueError:
                meta = {}
        rows.append({"pair_id": str(r["pair_id"]) if "pair_id" in df.columns else "row%d" % i,
                     "before_code": str(r["before_code"]), "after_code": str(r["after_code"]),
                     "class_name": meta.get("class_name")})
    return rows


def class_names(code: str) -> set:
    try:
        return {n.name for n in ast.walk(ast.parse(code)) if isinstance(n, ast.ClassDef)}
    except Exception:
        return set(re.findall(r"^\s*class\s+([A-Za-z_]\w*)", code, re.M))


_SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
         tokenize.ENDMARKER, tokenize.ENCODING}


def norm_tokens(code: str) -> set:
    """Token set with comments and layout dropped, string and number literals abstracted."""
    out = set()
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in _SKIP:
                continue
            if t.type == tokenize.STRING:
                out.add("<str>")
            elif t.type == tokenize.NUMBER:
                out.add("<num>")
            else:
                out.add(t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = set(re.findall(r"[A-Za-z_]\w*|\S", code))
    return out


def _ws(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in code.strip().splitlines() if ln.strip())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def contamination(rows: list, tasks: list, thr: float = JACCARD_MAX) -> dict:
    """Every real pair's before_code against every bench task's source: exact match
    (verbatim or whitespace-normalized), shared class name, normalized-token Jaccard >= thr.
    A pair that overlaps any task on any criterion is excluded from training."""
    tinfo = [(t["name"], t["source"].strip(), _ws(t["source"]), class_names(t["source"]),
              norm_tokens(t["source"])) for t in tasks]
    pairs, excluded = [], []
    for r in rows:
        b = r["before_code"]
        b_ws, b_cls, b_tok = _ws(b), class_names(b), norm_tokens(b)
        hits, best = [], (0.0, None)
        for name, src, src_ws, cls, tok in tinfo:
            why = []
            if b.strip() == src or b_ws == src_ws:
                why.append("exact")
            shared = sorted(b_cls & cls)
            if shared:
                why.append("class:" + ",".join(shared))
            j = jaccard(b_tok, tok)
            if j > best[0]:
                best = (j, name)
            if j >= thr:
                why.append("jaccard:%.3f" % j)
            if why:
                hits.append({"task": name, "why": why})
        rec = {"pair_id": r["pair_id"], "classes": sorted(b_cls),
               "max_jaccard": round(best[0], 4), "max_jaccard_task": best[1], "hits": hits}
        pairs.append(rec)
        if hits:
            excluded.append(rec)
    reasons = {"exact": 0, "class": 0, "jaccard": 0}
    for e in excluded:
        whys = {w.split(":")[0] for h in e["hits"] for w in h["why"]}
        for k in reasons:
            reasons[k] += int(k in whys)
    return {"n_pairs": len(rows), "n_tasks": len(tasks), "jaccard_threshold": thr,
            "n_excluded": len(excluded), "excluded_by_reason": reasons,
            "excluded_ids": [e["pair_id"] for e in excluded], "excluded": excluded,
            "max_jaccard_overall": max((p["max_jaccard"] for p in pairs), default=0.0),
            "pairs": pairs}


def contamination_report(rows=None, write: bool = True) -> dict:
    from . import bench
    rows = rows if rows is not None else load_real_corpus(REAL_OVERRIDE)
    res = contamination(rows, bench.load_tasks())
    if write:
        d = S.mdir(MODEL, "")
        S.write_json(os.path.join(d, "real_corpus_contamination.json"), res)
        with open(os.path.join(d, "real_corpus_contamination.md"), "w", encoding="utf-8") as f:
            f.write(contamination_md(res))
    return res


def contamination_md(res: dict) -> str:
    L = ["# Real corpus vs bench v3: contamination check (exploratory)", "",
         "%d real pairs x %d bench tasks. Criteria: exact source match (verbatim or "
         "whitespace-normalized), shared class name, normalized-token Jaccard >= %.2f. "
         "Overlapping pairs are excluded from training." % (
             res["n_pairs"], res["n_tasks"], res["jaccard_threshold"]), "",
         "- excluded: **%d** (exact %d, class name %d, Jaccard %d; a pair may meet several)"
         % (res["n_excluded"], res["excluded_by_reason"]["exact"],
            res["excluded_by_reason"]["class"], res["excluded_by_reason"]["jaccard"]),
         "- largest Jaccard of any pair to any task: %.3f" % res["max_jaccard_overall"], ""]
    if res["excluded"]:
        L += ["| pair | classes | overlapping tasks (reason) |", "|---|---|---|"]
        for e in res["excluded"]:
            L.append("| %s | %s | %s |" % (e["pair_id"], ", ".join(e["classes"]), "; ".join(
                "%s (%s)" % (h["task"], ", ".join(h["why"])) for h in e["hits"])))
    return "\n".join(L) + "\n"


def fits_budget(tok, r) -> bool:
    """True when neither the target nor the prompt of a row is truncated by the budget."""
    tgt = len(tok(str(r["after_code"]))["input_ids"])
    prm = len(tok(K.PROMPT_TRAIN.format(code=str(r["before_code"])))["input_ids"])
    return tgt <= K.MAX_TOK // 2 and prm <= K.MAX_TOK - tgt


def budget_stats(tok, rows) -> dict:
    """How the confirmatory budget (target <= MAX_TOK/2, prompt fills the rest) treats rows."""
    n_t, n_p, lens = 0, 0, []
    for r in rows:
        tgt = len(tok(str(r["after_code"]))["input_ids"])
        prm = len(tok(K.PROMPT_TRAIN.format(code=str(r["before_code"])))["input_ids"])
        t_used = min(tgt, K.MAX_TOK // 2)
        n_t += int(tgt > K.MAX_TOK // 2)
        n_p += int(prm > K.MAX_TOK - t_used)
        lens.append(prm + tgt)
    return {"n": len(rows), "target_truncated": n_t, "prompt_truncated": n_p,
            "mean_untruncated_tokens": float(np.mean(lens)) if lens else None}


# =========================================================================== session
class NextSession(R.Session):
    """The confirmatory Session (model, frozen taus, bench, decoding guards), plus the
    exploratory interventions and the real corpus."""

    def use(self, model_key: str):
        fresh = model_key != self.model_key
        super().use(model_key)
        if fresh:
            self.read_layer = self.probe.layer
            if R.Session.loader is None:
                want = (READ_LAYER if model_key == MODEL
                        else read_layer_of(model_key) if model_key in PROBE_HIDDEN else None)
                if self.read_layer != want:
                    raise SystemExit("REFUSING: the %s probe reads layer %d; the exploratory "
                                     "cells assume layer %s" % (model_key, self.read_layer, want))
                from .modeling import get_layers
                n = len(get_layers(self.model))
                if n != N_LAYERS.get(model_key):
                    raise SystemExit("REFUSING: %s has %d decoder layers; the exploratory cells "
                                     "assume %s" % (model_key, n, N_LAYERS.get(model_key)))
            self.real = None
            self.real_by = {}

    # -- real corpus (lazy) ----------------------------------------------------------
    def real_data(self, corpus: str = "real") -> dict:
        """corpus "real": all 170 pairs; "realfit": only the pairs the token budget does not
        truncate (its own gate file and re-bisected tau)."""
        by = self.__dict__.setdefault("real_by", {})
        if by.get(corpus):
            return by[corpus]
        from . import gate as G
        from .trainer import build_examples
        rows = load_real_corpus(REAL_OVERRIDE)
        cont = contamination_report(rows, write=True)
        bad = set(cont["excluded_ids"])
        rows = [r for r in rows if r["pair_id"] not in bad]
        if R.SMOKE:
            rows = rows[:SMOKE_REAL]
        if corpus == "realfit":
            rows = [r for r in rows if fits_budget(self.tok, r)]
        ex, kept = build_examples(self.tok, rows, self.model.device)
        used = [rows[i] for i in kept]
        ids = [r["pair_id"] for r in used]
        budget = budget_stats(self.tok, used)
        path = os.path.join(S.mdir(self.model_key, ""), "gate_%s.json" % corpus)
        scores = None
        if os.path.exists(path) and not R.SMOKE:
            c = S.read_json(path)
            if c.get("pair_ids") == ids:
                fresh = G.base_scores(self.tok, self.model, used[:K.SCORE_RECHECK_N], self.probe)
                if np.max(np.abs(fresh - np.asarray(c["scores"][:len(fresh)]))) <= K.SCORE_RECHECK_TOL:
                    scores = np.asarray(c["scores"])
        if scores is None:
            scores = G.base_scores(self.tok, self.model, used, self.probe)
        target = K.GATE_TARGETS["sel"]
        tau0 = float(self.taus["sel"])
        g0 = G.gates_at(scores, tau0)
        rec = {"pair_ids": ids, "scores": scores.tolist(), "n": len(ids), "target": target,
               "tol": K.GATE_TOL, "frozen_tau": tau0,
               "achieved_mean_frozen_tau": float(g0.mean()),
               "n_contamination_excluded": len(bad), "budget": budget, "smoke": R.SMOKE,
               "revision": self.revision}
        try:
            G.assert_gate_healthy(g0, tau=tau0, target=target, context="real corpus, frozen tau")
            rec.update(passes_guard_with_frozen_tau=True, rebisected=False, tau_used=tau0,
                       achieved_mean_used=float(g0.mean()))
        except G.GateCollapseError as e:
            tau1 = G.tau_for_target(scores, target)
            g1 = G.gates_at(scores, tau1)
            G.assert_gate_healthy(g1, tau=tau1, target=target, context="real corpus, re-bisected")
            rec.update(passes_guard_with_frozen_tau=False, guard_refusal=str(e), rebisected=True,
                       tau_used=tau1, achieved_mean_used=float(g1.mean()))
            print("[nextexp] real corpus: the frozen tau %.4f gives mean gate %.4f (guard "
                  "refused); RE-BISECTED tau = %.4f for the real corpus (mean gate %.4f)"
                  % (tau0, g0.mean(), tau1, g1.mean()), flush=True)
        S.write_json(path, rec)
        by[corpus] = {"examples": ex, "rows": used, "scores": scores, "rec": rec,
                      "tau": rec["tau_used"], "gates": G.gates_at(scores, rec["tau_used"])}
        if corpus == "real":
            self.real = by[corpus]
        return by[corpus]

    def _data(self, spec: Spec):
        """(examples, gate vector, tau) for a cell's corpus and objective."""
        if spec.corpus in ("real", "realfit"):
            rd = self.real_data(spec.corpus)
            if spec.gate is None:
                return rd["examples"], np.ones(len(rd["examples"])), None
            return rd["examples"], rd["gates"], rd["tau"]
        if spec.gate is None:
            return self.examples, np.ones(len(self.examples)), None
        return self.examples, self.gates_for(spec.gate), self.taus[spec.gate]

    # -- jobs ------------------------------------------------------------------------
    def train_x(self, job: XTrain) -> dict:
        from .trainer import train_one
        self.use(job.model)
        sp = job.spec
        ex, gates, tau = self._data(sp)
        f2 = dict(self.frozen.get("F2") or {})
        lora = sp.family == "F2"
        iv, diag = train_one(
            self.model, ex, gates, self.probe, family=sp.family, objective=sp.objective,
            lam=sp.lam, seed=job.seed, steps=R.SMOKE_STEPS if R.SMOKE else K.TRAIN_STEPS,
            lr=sp.lr,
            grad_ckpt=(bool(f2.get("grad_ckpt")) or bool(getattr(self, "force_grad_ckpt", False)))
            and lora,
            loss_scale=float(f2.get("loss_scale", 1.0)) if lora else 1.0,
            make_iv=lambda: make_intervention(self.model, sp, self.read_layer))
        meta = {"exploratory": True, "job": {"key": job.key, "cell": job.cell, "seed": job.seed,
                                             "model": job.model, "spec": asdict(sp)},
                "diag": diag, "tau": tau, "achieved_gate": diag["gate_mean_corpus"] if sp.gate else None,
                "read_layer": self.read_layer, "edit_layer": iv.edit_layer,
                "lora_layers": iv.lora_layers, "edit_layers": iv.edit_layers,
                # hidden-state indices (hidden h = output of decoder layer h - 1)
                "read_hidden": self.read_layer + 1,
                "edit_hidden": ([e + 1 for e in iv.edit_layers] if iv.edit_layers
                                else [iv.edit_layer + 1] if iv.edit_layer is not None else None),
                "n_examples": len(ex),
                "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                "revision": self.revision, "commit": self.commit, "smoke": R.SMOKE}
        if sp.corpus in ("real", "realfit"):
            rr = self.real_data(sp.corpus)["rec"]
            meta["real"] = {k: rr[k] for k in ("n", "rebisected", "frozen_tau", "tau_used",
                                               "achieved_mean_frozen_tau",
                                               "n_contamination_excluded")}
        save_iv(iv, adapter_path(job), meta)
        S.write_json(sidecar(job), {**meta, "pt_sha256": S.file_sha256(adapter_path(job))})
        S.ledger({"kind": "nx_train", "key": job.key, "sec": diag["sec"],
                  "vram_gb": diag["vram_gb"], "loss_final": diag["loss_final"], "smoke": R.SMOKE})
        del iv
        return diag

    def eval_x(self, job: XEval) -> dict:
        from .evaluate import eval_bench, summarize
        self.use(job.model)
        iv, extra = None, {}
        if job.arm != "base":
            t = train_of(job)
            path, side = adapter_path(t), sidecar(t)
            if not (os.path.exists(path) and os.path.exists(side)):
                raise SystemExit("REFUSING TO EVALUATE: adapter missing: %s" % path)
            am = S.read_json(side)
            if self.frozen and am.get("frozen_sha") != S.sha(self.frozen):
                raise SystemExit("REFUSING TO EVALUATE: %s was trained under a different "
                                 "frozen design" % path)
            if t.spec.gate:
                _, _, tau = self._data(t.spec)
                if am.get("tau") != tau:
                    raise SystemExit("REFUSING TO EVALUATE: %s was trained at tau %s, now %s"
                                     % (path, am.get("tau"), tau))
            sha_now = S.file_sha256(path)
            if sha_now != am.get("pt_sha256"):
                raise SystemExit("REFUSING TO EVALUATE: %s changed after training" % path)
            extra.update(adapter_sha256=sha_now, adapter_tau=am.get("tau"),
                         adapter_achieved_gate=am.get("achieved_gate"))
            iv = load_iv(self.model, path)
        t0 = time.time()
        gen = {"max_new": R.SMOKE_GEN} if R.SMOKE else {}
        recs = eval_bench(self.tok, self.model, self.tasks, self.prompts[job.prompt], iv=iv,
                          bs=self.bs, label=job.key, decoding=self.expected_decoding, **gen)
        summary = summarize(recs)
        out = {"meta": {"exploratory": True, "job": {"key": job.key, "arm": job.arm,
                                                     "prompt": job.prompt, "cell": job.cell,
                                                     "model": job.model},
                        "commit": self.commit, "smoke": R.SMOKE, "n_tasks": len(self.tasks),
                        "oracle_excluded": sorted(k for k, v in self.floor.items() if not v),
                        "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                        "revision": self.revision, "decoding": self.decoding,
                        "sec": round(time.time() - t0, 1), **extra},
               "summary": summary, "recs": recs}
        S.write_json(cell_path(job), out)
        S.ledger({"kind": "nx_eval", "key": job.key, **summary, "sec": out["meta"]["sec"],
                  "smoke": R.SMOKE})
        return summary


def _exclude(job: XTrain, err) -> None:
    rec = {"key": job.key, "cell": job.cell, "seed": job.seed, "error": str(err)}
    S.write_json(excluded_path(job), rec)
    S.ledger({"kind": "nx_nonfinite", **rec})
    print("[nextexp] NON-FINITE: %s. Run excluded (exploratory: no replacement seed)." % err,
          flush=True)


def execute(js: list, session: NextSession, max_hours: float | None = None) -> dict:
    t0, n_done, n_exc = time.time(), 0, 0
    fz = session.frozen or None
    todo = [j for j in js if not done(j, fz) and not is_excluded(j)]
    n_skip = len(js) - len(todo)
    stopped = False
    for j in todo:
        if is_excluded(j):
            continue
        if max_hours is not None and (time.time() - t0) / 3600 + j.minutes() / 60 > max_hours:
            print("[nextexp] budget of %.1f h reached; stopping cleanly before %s"
                  % (max_hours, j.key), flush=True)
            stopped = True
            break
        if isinstance(j, XTrain):
            from .trainer import NonFiniteError
            try:
                session.train_x(j)
            except NonFiniteError as e:
                _exclude(j, e)
                n_exc += 1
                continue
        else:
            t = train_of(j)
            if t is not None and not done(t, fz):
                print("[nextexp] skipping %s: its training is not done" % j.key, flush=True)
                continue
            session.eval_x(j)
        n_done += 1
    left = [j for j in js if not done(j, fz) and not is_excluded(j)]
    return {"done": n_done, "skipped": n_skip, "remaining": len(left), "excluded": n_exc,
            "stopped_on_budget": stopped, "hours": round((time.time() - t0) / 3600, 2)}


def status(frozen: dict | None, nseeds=None) -> dict:
    out = {}
    for p in sorted({c.priority for c in all_cells()}):
        js = jobs(p, nseeds)
        left = [j for j in js if not done(j, frozen) and not is_excluded(j)]
        out[str(p)] = {"jobs": len(js), "done": len(js) - len(left),
                       "excluded_trainings": sum(isinstance(j, XTrain) and is_excluded(j) for j in js),
                       "remaining_gpu_h": estimate(left)["gpu_hours"]}
    return out


def dry_run(frozen: dict | None, priority=None, nseeds=None) -> dict:
    out = {}
    want = _want(priority)
    for p in sorted({c.priority for c in all_cells()}):
        if want is not None and p not in want:
            continue
        js = jobs(p, nseeds)
        left = [j for j in js if not done(j, frozen) and not is_excluded(j)]
        pc = [c for c in all_cells() if c.priority == p]
        rec = {"cells": [c.name for c in pc], "seeds": seeds_of(p, nseeds), **estimate(js),
               "remaining": estimate(left)}
        models = list(dict.fromkeys(c.model for c in pc))
        if len(models) > 1:
            rec["by_model"] = {m: estimate([j for j in js if j.model == m]) for m in models}
        if p in BUDGET_GPU_H:
            rec["budget_gpu_h"] = BUDGET_GPU_H[p]
            rec["over_budget"] = rec["gpu_hours"] > BUDGET_GPU_H[p]
        out[str(p)] = rec
    tot = [j for p in out for j in jobs(int(p), nseeds)]
    out["total"] = estimate(tot)
    return out


# =========================================================================== report
def _ci_paired(a: dict, b: dict) -> dict:
    from scipy import stats
    common = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in common], float)
    n = len(d)
    if n == 0:
        return {"n": 0, "kind": "paired"}
    m = float(d.mean())
    if n < 2:
        return {"n": n, "kind": "paired", "mean": m, "lo": None, "hi": None}
    se = float(d.std(ddof=1) / np.sqrt(n))
    h = float(stats.t.ppf(0.975, n - 1)) * se
    return {"n": n, "kind": "paired", "mean": m, "lo": m - h, "hi": m + h}


def _ci_welch(a: dict, b: dict) -> dict:
    from scipy import stats
    x, y = np.array(list(a.values()), float), np.array(list(b.values()), float)
    if len(x) < 2 or len(y) < 2:
        return {"n": "%d vs %d" % (len(x), len(y)), "kind": "welch",
                "mean": float(x.mean() - y.mean()) if len(x) and len(y) else None}
    va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = float(np.sqrt(va + vb))
    m = float(x.mean() - y.mean())
    if se == 0:
        return {"n": "%d vs %d" % (len(x), len(y)), "kind": "welch", "mean": m, "lo": m, "hi": m}
    df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
    h = float(stats.t.ppf(0.975, df)) * se
    return {"n": "%d vs %d" % (len(x), len(y)), "kind": "welch", "mean": m, "lo": m - h, "hi": m + h}


def load_results(frozen: dict | None, allow_smoke: bool = False) -> dict:
    """{cell name: {prompt: {seed: summary}}}; BASE under seed -1."""
    names = {c.name: c for c in all_cells()}
    out = {n: {"neutral": {}, "directive": {}} for n in names}
    want = S.sha(frozen) if frozen else None
    for j in jobs():
        if not isinstance(j, XEval) or not os.path.exists(cell_path(j)):
            continue
        c = S.read_json(cell_path(j))
        m = c["meta"]
        if m.get("smoke") and not allow_smoke:
            raise SystemExit("REFUSING: smoke cell in the exploratory report: %s" % j.key)
        if want and m.get("frozen_sha") != want:
            continue
        seed = -1 if j.arm == "base" else train_of(j).seed
        out[j.cell][j.prompt][seed] = c["summary"]
    return out


def default_core_out() -> str | None:
    """The main checkout's confirmatory `runs` tree (read-only), found via git."""
    try:
        p = subprocess.run(["git", "-C", K.REPO, "rev-parse", "--path-format=absolute",
                            "--git-common-dir"], capture_output=True, text=True,
                           timeout=10).stdout.strip()
    except Exception:
        return None
    if not p:
        return None
    cand = os.path.join(os.path.dirname(os.path.normpath(p)), "runs")
    return cand if os.path.isdir(cand) else None


def load_core(core_out: str | None, frozen: dict | None, family: str, lr: float) -> dict:
    """Core task-only cells {prompt: {seed: summary}} from the confirmatory tree. READ ONLY:
    only opens existing files for reading; never lists or writes anything else."""
    res = {"neutral": {}, "directive": {}}
    if not core_out or not frozen:
        return res
    cdir = os.path.join(core_out, MODEL, "cells")
    if not os.path.isdir(cdir):
        return res
    lo, n = K.SEEDS["confirm"][0], int(frozen.get("n_confirm", 0))
    want = S.sha(frozen)
    for s in range(lo, lo + n):
        arm = D.Train(MODEL, family, "task", None, 0.0, lr, s).key
        for pr in res:
            path = os.path.join(cdir, "bench__%s__%s.json" % (arm, pr))
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    c = json.load(f)
            except (OSError, ValueError):
                continue                          # a file being written right now
            m = c.get("meta", {})
            if m.get("smoke") or m.get("frozen_sha") != want:
                continue
            res[pr][s] = c["summary"]
    return res


def _metric(d: dict, metric: str) -> dict:
    return {s: v[metric] for s, v in d.items() if v.get(metric) is not None}


CONTRASTS = [
    # (priority, label, a, b, kind) ; b may be ("core", family, lr)
    (1, "D2a - D1: does alignment (lam 0.3) rescue aggressive (lr 1e-3) LoRA?", "D2a", "D1", "paired"),
    (1, "D2b - D1: does alignment (lam 3) rescue aggressive (lr 1e-3) LoRA?", "D2b", "D1", "paired"),
    (1, "D1 - REF2: F2 task-only, lr 1e-3 vs 3e-4 (paired, seeds 200-211)", "D1", "REF2", "paired"),
    (1, "D1 - core F2 task-only lr 3e-4 (unpaired; confirmatory cells, read-only)", "D1",
     ("core", "F2", 3e-4), "welch"),
    (1, "D3 - REF1: F1 task-only, lr 3e-4 vs 1e-3", "D3", "REF1", "paired"),
    (1, "D4 - D3: does alignment still help the F1 edit at lr 3e-4?", "D4", "D3", "paired"),
    (1, "D4 - L2@25: F1 probe lam 3, lr 3e-4 vs 1e-3", "D4", "L2@25", "paired"),
    (1, "REF1 - core F1 task-only lr 1e-3 (sanity: same config, other seeds; unpaired)", "REF1",
     ("core", "F1", 1e-3), "welch"),
    (2, "R2 - R1: alignment on real data, F1", "R2", "R1", "paired"),
    (2, "R4 - R3: alignment on real data, F2", "R4", "R3", "paired"),
    (2, "R1 - REF1: real vs synthetic corpus, F1 task-only lr 1e-3", "R1", "REF1", "paired"),
    (2, "R3 - REF2: real vs synthetic corpus, F2 task-only lr 3e-4", "R3", "REF2", "paired"),
    (2, "R2f - R1f: alignment on untruncated real data, F1", "R2f", "R1f", "paired"),
    (2, "R4f - R3f: alignment on untruncated real data, F2", "R4f", "R3f", "paired"),
    (2, "R1f - REF1: untruncated real vs synthetic corpus, F1 task-only lr 1e-3", "R1f", "REF1", "paired"),
    (2, "R3f - REF2: untruncated real vs synthetic corpus, F2 task-only lr 3e-4", "R3f", "REF2", "paired"),
    (2, "R1f - R1: untruncated vs all real pairs, F1 task-only", "R1f", "R1", "paired"),
    (2, "R3f - R3: untruncated vs all real pairs, F2 task-only", "R3f", "R3", "paired"),
    (3, "L1@5 - REF1: task-only edit at layer 5 vs 25", "L1@5", "REF1", "paired"),
    (3, "L1@15 - REF1: task-only edit at layer 15 vs 25", "L1@15", "REF1", "paired"),
    (3, "L1@35 - REF1: task-only edit at layer 35 vs 25", "L1@35", "REF1", "paired"),
    (3, "L2@5 - L2@25: probe edit at layer 5 vs 25", "L2@5", "L2@25", "paired"),
    (3, "L2@15 - L2@25: probe edit at layer 15 vs 25", "L2@15", "L2@25", "paired"),
    (3, "L2@5 - L1@5: alignment at layer 5", "L2@5", "L1@5", "paired"),
    (3, "L2@15 - L1@15: alignment at layer 15", "L2@15", "L1@15", "paired"),
    (3, "L2@25 - REF1: alignment at layer 25 (the probe layer)", "L2@25", "REF1", "paired"),
    (3, "L3@5 - L3@25: LoRA on layer 5 vs layer 25 only", "L3@5", "L3@25", "paired"),
    (3, "L3@20-30 - L3@25: LoRA on layers 20-30 vs layer 25 only", "L3@20-30", "L3@25", "paired"),
    (3, "L3@25 - REF2: LoRA on layer 25 only vs all layers", "L3@25", "REF2", "paired"),
    (3, "L3@5 - REF2: LoRA on layer 5 only vs all layers", "L3@5", "REF2", "paired"),
    (3, "L3@20-30 - REF2: LoRA on layers 20-30 vs all layers", "L3@20-30", "REF2", "paired"),
]
METRICS = (("neutral", "pass", "neutral pass"), ("directive", "joint", "directive joint-win"))


def report(frozen: dict | None, core_out: str | None = None, allow_smoke: bool = False) -> dict:
    res = load_results(frozen, allow_smoke)
    cells_out = []
    for c in all_cells():
        r = res[c.name]
        npass = _metric(r["neutral"], "pass")
        dj = _metric(r["directive"], "joint")
        nj = _metric(r["neutral"], "joint")
        exc = 0 if c.spec is None else sum(
            os.path.exists(excluded_path(XTrain(c.model, c.spec, s, c.name)))
            for s in seeds_of(c.priority))
        cells_out.append({
            "cell": c.name, "priority": c.priority, "desc": c.desc,
            "n_neutral": len(npass), "n_directive": len(dj), "excluded": exc,
            "neutral_pass": float(np.mean(list(npass.values()))) if npass else None,
            "neutral_pass_sd": float(np.std(list(npass.values()), ddof=1)) if len(npass) > 1 else None,
            "n_collapsed": int(sum(v < COLLAPSE_PASS for v in npass.values())),
            "neutral_joint": float(np.mean(list(nj.values()))) if nj else None,
            "directive_joint": float(np.mean(list(dj.values()))) if dj else None})
    core = {}
    for (fam, lr) in (("F2", 3e-4), ("F1", 1e-3)):
        core[(fam, lr)] = load_core(core_out, frozen, fam, lr)
    con = []
    for pri, label, a, b, kind in CONTRASTS:
        for prompt, metric, mlabel in METRICS:
            xa = _metric(res[a][prompt], metric)
            if isinstance(b, tuple):
                xb = _metric(core[(b[1], b[2])][prompt], metric)
                if not xb:
                    con.append({"priority": pri, "label": label, "metric": mlabel,
                                "skipped": "core cells not accessible"})
                    continue
            else:
                xb = _metric(res[b][prompt], metric)
            ci = _ci_paired(xa, xb) if kind == "paired" else _ci_welch(xa, xb)
            con.append({"priority": pri, "label": label, "metric": mlabel, **ci})
    gr = os.path.join(K.OUT, MODEL, "gate_real.json")
    cr = os.path.join(K.OUT, MODEL, "real_corpus_contamination.json")
    real = {}
    if os.path.exists(gr):
        g = S.read_json(gr)
        real["gate"] = {k: v for k, v in g.items() if k not in ("scores", "pair_ids")}
    if os.path.exists(cr):
        c = S.read_json(cr)
        real["contamination"] = {k: c[k] for k in ("n_pairs", "n_tasks", "n_excluded",
                                                   "excluded_by_reason", "excluded_ids",
                                                   "max_jaccard_overall")}
    out = {"exploratory": True, "seeds": SEEDS, "collapse_threshold": COLLAPSE_PASS,
           "core_out": core_out, "cells": cells_out, "contrasts": con, "real": real,
           "seeds_e": SEEDS_E, "e2": e2_report(res, core_out, frozen),
           "e3": e3_report(res, core_out, frozen)}
    S.write_json(os.path.join(K.OUT, "NEXT_RESULTS.json"), out)
    with open(os.path.join(K.OUT, "NEXT_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(out))
    return out


# --------------------------------------------------------------------------- E2 / E3 report
_EMPTY = {"neutral": {}, "directive": {}}


def _read_core_summary(path: str, want: str):
    """READ ONLY: one confirmatory cell's summary, or None (missing, torn, smoke, other
    frozen design)."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError):
        return None
    m = c.get("meta", {})
    if m.get("smoke") or m.get("frozen_sha") != want:
        return None
    return c.get("summary")


def _core_seeds(model: str, frozen: dict) -> list:
    """Block 1 (qwen3b) or block 4 seeds, plus the pre-registered replacement allowance."""
    if model == MODEL:
        lo, n = K.SEEDS["confirm"][0], int(frozen.get("n_confirm", 0))
    else:
        lo, n = K.SEEDS["rq3"][0], len(K.SEEDS["rq3"])
    return list(range(lo, lo + n + max(1, n // 10)))


def load_core_arm(core_out, frozen, model: str, objective: str, gate, lam: float,
                  lr: float) -> dict:
    """Confirmatory F1 cells {prompt: {seed: summary}} of one model (blocks 1 / 4). READ
    ONLY: only opens existing files; a seed whose group was excluded is skipped."""
    res = {"neutral": {}, "directive": {}}
    if not core_out or not frozen:
        return res
    cdir = os.path.join(core_out, model, "cells")
    if not os.path.isdir(cdir):
        return res
    want = S.sha(frozen)
    for s in _core_seeds(model, frozen):
        if os.path.exists(os.path.join(core_out, model, "excluded", "F1__s%d.json" % s)):
            continue
        arm = D.Train(model, "F1", objective, gate, lam, lr, s).key
        for pr in res:
            sm = _read_core_summary(os.path.join(cdir, "bench__%s__%s.json" % (arm, pr)), want)
            if sm is not None:
                res[pr][s] = sm
    return res


def load_core_base(core_out, frozen, model: str) -> dict:
    res = {"neutral": {}, "directive": {}}
    if not core_out or not frozen:
        return res
    for pr in res:
        sm = _read_core_summary(os.path.join(core_out, model, "cells",
                                             "bench__base__%s.json" % pr), S.sha(frozen))
        if sm is not None:
            res[pr][-1] = sm
    return res


def _summ(d: dict) -> dict:
    npass = _metric(d["neutral"], "pass")
    dj = _metric(d["directive"], "joint")
    return {"n": len(npass), "n_directive": len(dj),
            "neutral_pass": float(np.mean(list(npass.values()))) if npass else None,
            "n_collapsed": int(sum(v < COLLAPSE_PASS for v in npass.values())),
            "directive_joint": float(np.mean(list(dj.values()))) if dj else None}


def _diff(a: dict, b: dict, paired: bool) -> dict:
    out = {}
    for prompt, metric, mlabel in METRICS:
        xa, xb = _metric(a[prompt], metric), _metric(b[prompt], metric)
        out[mlabel] = _ci_paired(xa, xb) if paired else _ci_welch(xa, xb)
    return out


def _pick_ref(a: dict, cands: list):
    """The first usable reference: a paired one needs common seeds with `a`; an unpaired
    one needs any data. cands: [(label, lazy data factory, paired)]."""
    have = set(_metric(a["neutral"], "pass"))
    for label, get, paired in cands:
        data = get()
        got = set(_metric(data["neutral"], "pass"))
        if paired and have & got or (not paired and got):
            return label, data, paired
    return None, None, None


def _e3_refs(res, core_out, frozen, model: str, objective: str) -> list:
    """Probe-locus references for an E3 cell of `model`, in preference order."""
    lam = 0.0 if objective == "task" else E3_LAM
    gate = None if objective == "task" else "sel"
    if model == MODEL:
        p3 = "REF1" if objective == "task" else "L2@25"
        return [("PAIRED: %s (probe locus, seeds 300-304)" % e3_name("r", model, objective),
                 lambda: res.get(e3_name("r", model, objective), _EMPTY), True),
                ("UNPAIRED: nextexp %s (probe locus, seeds 200-211)" % p3,
                 lambda: res.get(p3, _EMPTY), False),
                ("UNPAIRED: confirmatory block-1 F1 %s lam %g lr 1e-3 (read-only)"
                 % (objective, lam), lambda: load_core_arm(core_out, frozen, model, objective,
                                                           gate, lam, E3_LR), False)]
    name = e2_name(model, lam, E3_LR)
    out = [("PAIRED: %s (probe locus, seeds 300-304)" % name, lambda: res.get(name, _EMPTY),
            True)]
    if objective == "task":
        out.append(("UNPAIRED: confirmatory block-4 F1 task-only lr 1e-3 (read-only)",
                    lambda: load_core_arm(core_out, frozen, model, "task", None, 0.0, E3_LR),
                    False))
    else:
        lq = (frozen or {}).get("rq3", {}).get(model, {}).get("lambda")
        if lq is not None:
            out.append(("UNPAIRED: confirmatory block-4 F1 probe lam %g (NOT %g) lr 1e-3 "
                        "(read-only)" % (lq, E3_LAM),
                        lambda: load_core_arm(core_out, frozen, model, "probe", "sel",
                                              float(lq), E3_LR), False))
    return out


def e2_report(res: dict, core_out, frozen) -> dict:
    """Per model: the lambda x lr table, the paired anchor vs task-only at the same lr, and
    the collapse-preventing calibration rule (smallest lambda in {0, 1, 3, 10}, at each lr,
    whose mean neutral pass >= the model's base neutral pass)."""
    out = {}
    empty = {"neutral": {}, "directive": {}}
    for m in E2_MODELS:
        b = res.get("E2.%s.BASE" % m, empty)
        src = "E2 BASE cell"
        if -1 not in b["neutral"]:
            b, src = load_core_base(core_out, frozen, m), "confirmatory base cell (read-only)"
        base_pass = b["neutral"][-1]["pass"] if -1 in b["neutral"] else None
        base_dj = b["directive"][-1]["joint"] if -1 in b["directive"] else None
        rows = []
        for lr in E2_LRS:
            t = res.get(e2_name(m, 0.0, lr), empty)
            for lam in (0.0,) + E2_LAMS:
                name = e2_name(m, lam, lr)
                r = res.get(name, empty)
                row = {"cell": name, "lam": lam, "lr": lr, **_summ(r)}
                if lam > 0:
                    row["anchor"] = _diff(r, t, True)
                rows.append(row)
        calib = []
        for lr in E2_LRS:
            cand = [r for r in rows if r["lr"] == lr]
            pick = next((r for r in cand if base_pass is not None
                         and r["neutral_pass"] is not None
                         and r["neutral_pass"] >= base_pass), None)
            calib.append({"lr": lr, "lam": pick["lam"] if pick else None,
                          "neutral_pass": pick["neutral_pass"] if pick else None,
                          "directive_joint": pick["directive_joint"] if pick else None,
                          "n": pick["n"] if pick else None,
                          "complete": all(r["n"] > 0 for r in cand)})
        jw = (frozen or {}).get("rq3", {}).get(m, {}).get("lambda")
        out[m] = {"probe_hidden": PROBE_HIDDEN[m], "edit_layer": read_layer_of(m),
                  "base_pass": base_pass, "base_directive_joint": base_dj,
                  "base_src": src if base_pass is not None else None, "rows": rows,
                  "calibration": calib, "jointwin_rule_lambda": jw}
    return out


def e3_report(res: dict, core_out, frozen) -> dict:
    out = {"depth": [], "multi": [], "anchor": []}
    specs = {c.name: c.spec for c in e3_cells()}
    for kind, models in (("d", E3_DEPTH_MODELS), ("m", tuple(E3_MULTI_HIDDEN))):
        for m in models:
            got = {}
            for obj, _ in _objs():
                name = e3_name(kind, m, obj)
                a = res.get(name, _EMPTY)
                got[obj] = a
                label, ref, paired = _pick_ref(a, _e3_refs(res, core_out, frozen, m, obj))
                spec = specs[name]
                eh = ([x + 1 for x in spec.edit_layers] if spec.edit_layers
                      else [spec.edit_layer + 1])
                out["depth" if kind == "d" else "multi"].append({
                    "cell": name, "model": m, "objective": obj, "edit_hidden": eh,
                    "read_hidden": PROBE_HIDDEN[m], **_summ(a), "ref": label,
                    "ref_summary": _summ(ref) if ref else None, "paired": paired,
                    "diff": _diff(a, ref, paired) if ref else None})
            out["anchor"].append({"cell": e3_name(kind, m, "probe") + " - " + e3_name(kind, m, "task"),
                                  "model": m, **_diff(got["probe"], got["task"], True)})
    return out


def _cif(c: dict | None) -> str:
    if not c or c.get("mean") is None:
        return "-"
    ci = "" if c.get("lo") is None else " [%s, %s]" % (_f(c["lo"]), _f(c["hi"]))
    return "%s%s (n=%s%s)" % (_f(c["mean"]), ci, c["n"], "" if c.get("kind") == "paired"
                              else ", Welch")


def e2_e3_markdown(out: dict) -> list:
    e2, e3 = out.get("e2") or {}, out.get("e3") or {}
    if not e2 and not e3:
        return []
    L = ["", "## E2 (priority 4): per-model regularization strength x learning rate", "",
         "Seeds %s. F1 edit at each model's probe locus, gate 0.19 at the model's frozen tau. "
         "Anchor = paired difference (probe - task-only at the same lr) over common seeds, "
         "95%% t-interval." % ("%d-%d" % (out["seeds_e"][0], out["seeds_e"][-1])), ""]
    for m, r in e2.items():
        L += ["### %s (probe hidden %d = output of layer %d)" % (m, r["probe_hidden"], r["edit_layer"]),
              "", "- base: neutral pass %s, directive joint-win %s (%s)" % (
                  _f(r["base_pass"]), _f(r["base_directive_joint"]), r["base_src"] or "not run yet"),
              "", "| lr | lambda | n | neutral pass | #collapsed (<%.2f) | directive joint-win | "
              "anchor: neutral pass vs task-only | anchor: directive joint-win vs task-only |"
              % out["collapse_threshold"], "|---|---|---|---|---|---|---|---|"]
        for row in r["rows"]:
            a = row.get("anchor") or {}
            L.append("| %s | %g | %d | %s | %d | %s | %s | %s |" % (
                _lr_s(row["lr"]), row["lam"], row["n"], _f(row["neutral_pass"]),
                row["n_collapsed"], _f(row["directive_joint"]),
                _cif(a.get("neutral pass")) if row["lam"] else "(reference)",
                _cif(a.get("directive joint-win")) if row["lam"] else "(reference)"))
        L.append("")
    L += ["### Collapse-preventing calibration rule", "",
          "Smallest lambda in {0, 1, 3, 10} (0 = task-only), at each lr, whose mean neutral pass "
          ">= the model's base neutral pass; the joint-win-rule lambda is the frozen RQ3 choice "
          "(maximal dev joint-win), for comparison.", "",
          "| model | lr | base pass | lambda (rule) | neutral pass | directive joint-win | n | "
          "all lambdas run | joint-win-rule lambda |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in e2.items():
        for c in r["calibration"]:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                m, _lr_s(c["lr"]), _f(r["base_pass"]),
                "none" if c["lam"] is None else "%g" % c["lam"], _f(c["neutral_pass"]),
                _f(c["directive_joint"]), "-" if c["n"] is None else c["n"],
                "yes" if c["complete"] else "NO", "-" if r["jointwin_rule_lambda"] is None
                else "%g" % r["jointwin_rule_lambda"]))
    L += ["", "## E3 (priority 5): edit depth and multi-layer edits", "",
          "L_align is read at the probe locus with the frozen probe and tau in every cell. "
          "Difference = cell - reference (probe-locus single edit, same objective). PAIRED "
          "references share seeds 300-304; UNPAIRED ones (Welch) are other seeds, read-only, "
          "and labelled.", ""]
    for key, title in (("depth", "Depth (~72% relative depth)"), ("multi", "Multi-layer edits")):
        L += ["### %s" % title, "",
              "| cell | edit hidden | read hidden | n | neutral pass | #collapsed | directive "
              "joint-win | reference | ref pass | ref joint-win | diff neutral pass | diff "
              "directive joint-win |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in e3.get(key, []):
            rs, d = r["ref_summary"] or {}, r["diff"] or {}
            L.append("| %s | %s | %d | %d | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                r["cell"], ",".join(map(str, r["edit_hidden"])), r["read_hidden"], r["n"],
                _f(r["neutral_pass"]), r["n_collapsed"], _f(r["directive_joint"]),
                r["ref"] or "none available", _f(rs.get("neutral_pass")),
                _f(rs.get("directive_joint")), _cif(d.get("neutral pass")),
                _cif(d.get("directive joint-win"))))
        L.append("")
    if e3.get("anchor"):
        L += ["### Anchor within each E3 configuration (probe - task-only, paired)", "",
              "| contrast | neutral pass | directive joint-win |", "|---|---|---|"]
        for a in e3["anchor"]:
            L.append("| %s | %s | %s |" % (a["cell"], _cif(a.get("neutral pass")),
                                          _cif(a.get("directive joint-win"))))
    return L


def _f(x, d=3):
    return "-" if x is None else ("%.*f" % (d, x))


def to_markdown(out: dict) -> str:
    L = ["# Paper 2: next experiments (EXPLORATORY)", "",
         "**Exploratory, not pre-registered.** None of these cells enters the confirmatory "
         "analysis. Seeds %d-%d; qwen3b; bench v3 (66 tasks); confirmatory decoding and "
         "scoring. Collapsed run: neutral pass < %.2f. Directive joint-win = test pass AND "
         "mean LCOM4 strictly improves, under the directive prompt."
         % (out["seeds"][0], out["seeds"][-1], out["collapse_threshold"])
         + (" Priorities 4-5 (cells E2.*, E3*.*) use seeds %d-%d and the model named in the "
            "cell." % (out["seeds_e"][0], out["seeds_e"][-1]) if out.get("seeds_e") else ""), "",
         "## Cells", "",
         "| P | cell | description | n (neu/dir) | excl. | neutral pass (SD) | #collapsed | "
         "neutral joint | directive joint-win |", "|---|---|---|---|---|---|---|---|---|"]
    for c in out["cells"]:
        L.append("| %d | %s | %s | %d/%d | %d | %s (%s) | %d | %s | %s |" % (
            c["priority"], c["cell"], c["desc"], c["n_neutral"], c["n_directive"], c["excluded"],
            _f(c["neutral_pass"]), _f(c["neutral_pass_sd"]), c["n_collapsed"],
            _f(c["neutral_joint"]), _f(c["directive_joint"])))
    L += ["", "## Contrasts (mean difference, 95% CI; paired over common seeds unless "
          "marked unpaired/Welch)", "",
          "| P | contrast | metric | n | diff | 95% CI |", "|---|---|---|---|---|---|"]
    for c in out["contrasts"]:
        if "skipped" in c:
            L.append("| %d | %s | %s | - | - | skipped: %s |" % (c["priority"], c["label"],
                                                              c["metric"], c["skipped"]))
            continue
        ci = "-" if c.get("lo") is None else "[%s, %s]" % (_f(c["lo"]), _f(c["hi"]))
        L.append("| %d | %s | %s | %s | %s | %s |" % (c["priority"], c["label"], c["metric"],
                                                     c["n"], _f(c.get("mean")), ci))
    r = out.get("real", {})
    L += ["", "## Real corpus", ""]
    if "contamination" in r:
        c = r["contamination"]
        L.append("- contamination: %d of %d pairs excluded (exact %d, class name %d, Jaccard "
                 ">= %.1f %d); largest Jaccard %.3f; ids: %s" % (
                     c["n_excluded"], c["n_pairs"], c["excluded_by_reason"]["exact"],
                     c["excluded_by_reason"]["class"], JACCARD_MAX,
                     c["excluded_by_reason"]["jaccard"], c["max_jaccard_overall"],
                     ", ".join(c["excluded_ids"]) or "none"))
    if "gate" in r:
        g = r["gate"]
        L.append("- gate: frozen tau %.4f gives mean gate %.4f on the %d training pairs (target "
                 "%.2f +- %.2f); guard %s%s" % (
                     g["frozen_tau"], g["achieved_mean_frozen_tau"], g["n"], g["target"], g["tol"],
                     "PASSED" if g.get("passes_guard_with_frozen_tau") else "REFUSED",
                     "; RE-BISECTED tau %.4f (mean gate %.4f) used for R2/R4" % (
                         g["tau_used"], g["achieved_mean_used"]) if g.get("rebisected") else ""))
        b = g.get("budget", {})
        if b:
            L.append("- budget (target <= %d tokens, prompt fills the rest of %d): %d of %d "
                     "targets and %d prompts truncated" % (K.MAX_TOK // 2, K.MAX_TOK,
                                                           b["target_truncated"], b["n"],
                                                           b["prompt_truncated"]))
    if not r:
        L.append("- not run yet")
    L += e2_e3_markdown(out)
    return "\n".join(L) + "\n"


# =========================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--priority", nargs="+", help="one or more of 1-5 (space- or "
                    "comma-separated); default: all, in order")
    ap.add_argument("--seeds-per-cell", help="run only the first N seeds of each cell: 'N' "
                    "(every selected priority) or 'P:N[,P:N]' (e.g. '3:6'); default: all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--contamination", action="store_true")
    ap.add_argument("--core-out", help="confirmatory runs tree to READ for the core "
                    "comparators (default: the main checkout's runs/, via git)")
    a = ap.parse_args(argv)
    if a.priority:
        pr = [int(x) for p in a.priority for x in str(p).replace(",", " ").split()]
        bad = [p for p in pr if p not in PRIORITIES and p != 0]
        if bad:
            ap.error("--priority: unknown %s (priorities are %s)" % (bad, sorted(PRIORITIES)))
        a.priority = sorted(set(pr)) if pr and 0 not in pr else None
    else:
        a.priority = None
    nseeds = parse_nseeds(a.seeds_per_cell)
    out = resolve_out()
    print("[nextexp] EXPLORATORY queue; output %s" % out, flush=True)
    if a.contamination:
        res = contamination_report()
        print(json.dumps({k: res[k] for k in ("n_pairs", "n_tasks", "n_excluded",
                                              "excluded_by_reason", "excluded_ids",
                                              "max_jaccard_overall")}, indent=1))
        return
    frozen = D.load_frozen(required=not (a.status or a.dry_run or a.report))
    if a.status:
        print(json.dumps(status(frozen, nseeds), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(frozen, a.priority, nseeds), indent=1))
        return
    if a.report:
        core = a.core_out if a.core_out else default_core_out()
        res = report(frozen, core)
        print("[nextexp] wrote %s (core comparators from %s)"
              % (os.path.join(K.OUT, "NEXT_RESULTS.md"), core or "nowhere"), flush=True)
        return res
    js = jobs(a.priority, nseeds)
    est = estimate([j for j in js if not done(j, frozen) and not is_excluded(j)])
    print("[nextexp] %d jobs, %d remaining (%d train, %d eval), about %.1f GPU-h"
          % (len(js), est["train"] + est["eval"], est["train"], est["eval"], est["gpu_hours"]),
          flush=True)
    res = execute(js, NextSession(frozen), a.max_hours)
    print("[nextexp] %s" % json.dumps(res), flush=True)
    if res["remaining"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
