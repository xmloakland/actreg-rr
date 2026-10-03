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

    @property
    def gate(self):
        return "sel" if self.objective == "probe" else None

    @property
    def locus(self) -> str:
        if self.family == "F1":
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
        f = REAL_TRAIN_FACTOR if self.spec.corpus == "real" else 1.0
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
    return c


def jobs(priority: int | None = None) -> list:
    """Priority-ordered; within a priority, seed-major (trainings of seed s, then its evals)."""
    cells = all_cells()
    out = []
    for p in sorted({c.priority for c in cells}):
        if priority is not None and p != priority:
            continue
        pc = [c for c in cells if c.priority == p]
        for c in pc:
            if c.spec is None:
                out += [XEval(MODEL, "base", pr, None, c.name) for pr in ("neutral", "directive")]
        trained = [c for c in pc if c.spec is not None]
        for s in SEEDS:
            trs = [XTrain(MODEL, c.spec, s, c.name) for c in trained]
            out += trs
            for t in trs:
                out += [XEval(MODEL, t.key, pr, t.spec, t.cell) for pr in ("neutral", "directive")]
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
                     edit_layer: int | None = None, lora_layers=None):
            if family not in K.FAMILIES:
                raise ValueError("unknown family %r" % family)
            self.model, self.family, self.layer = model, family, int(layer)
            self.spec = K.FAMILIES[family]
            self.kind = self.spec["kind"]
            self.stash, self._handles, self._swapped = {}, [], []
            n_layers = len(get_layers(model))
            dev = next(model.parameters()).device
            if seed is not None:
                torch.manual_seed(seed)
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
                for name, mod in model.named_modules():
                    leaf = name.rsplit(".", 1)[-1]
                    if leaf not in self.spec["targets"] or not isinstance(mod, nn.Linear):
                        continue
                    m = _LAYER_RE.search(name)
                    if m is None:
                        raise RuntimeError("cannot read the layer index of %s" % name)
                    if int(m.group(1)) in sel:
                        self.lora[name] = LoRALinear(mod, self.spec["rank"], self.spec["alpha"])
                want = len(self.spec["targets"]) * len(sel)
                if len(self.lora) != want:
                    raise RuntimeError("LoRA wrapped %d modules, expected %d" % (len(self.lora), want))

        def attach(self):
            if self._handles or self._swapped:
                return
            if self.kind != "residual":
                return super().attach()        # swap the selected modules, stash the read layer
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

    return LocusIntervention


def make_intervention(model, spec: Spec, read_layer: int, seed: int | None = None):
    LI = _intervention_classes()
    if spec.family == "F1":
        if spec.objective == "probe" and spec.edit_layer > read_layer:
            raise ValueError("an edit after the read layer gives L_align no gradient")
        return LI(model, "F1", read_layer, seed, edit_layer=spec.edit_layer)
    return LI(model, spec.family, read_layer, seed, lora_layers=spec.lora_layers)


def save_iv(iv, path: str, meta: dict):
    import torch
    tmp = path + ".tmp"
    torch.save({"nextexp": True, "family": iv.family, "layer": iv.layer,
                "edit_layer": iv.edit_layer, "lora_layers": iv.lora_layers,
                "state": iv.state(), "meta": meta}, tmp)
    os.replace(tmp, path)


def load_iv(model, path: str):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    LI = _intervention_classes()
    iv = LI(model, d["family"], d["layer"], edit_layer=d["edit_layer"],
            lora_layers=d["lora_layers"])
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
            if R.Session.loader is None and self.read_layer != READ_LAYER:
                raise SystemExit("REFUSING: the %s probe reads layer %d; the exploratory cells "
                                 "assume layer %d" % (model_key, self.read_layer, READ_LAYER))
            self.real = None

    # -- real corpus (lazy) ----------------------------------------------------------
    def real_data(self) -> dict:
        if getattr(self, "real", None):
            return self.real
        from . import gate as G
        from .trainer import build_examples
        rows = load_real_corpus(REAL_OVERRIDE)
        cont = contamination_report(rows, write=True)
        bad = set(cont["excluded_ids"])
        rows = [r for r in rows if r["pair_id"] not in bad]
        if R.SMOKE:
            rows = rows[:SMOKE_REAL]
        ex, kept = build_examples(self.tok, rows, self.model.device)
        used = [rows[i] for i in kept]
        ids = [r["pair_id"] for r in used]
        budget = budget_stats(self.tok, used)
        path = os.path.join(S.mdir(self.model_key, ""), "gate_real.json")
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
        self.real = {"examples": ex, "rows": used, "scores": scores, "rec": rec,
                     "tau": rec["tau_used"], "gates": G.gates_at(scores, rec["tau_used"])}
        return self.real

    def _data(self, spec: Spec):
        """(examples, gate vector, tau) for a cell's corpus and objective."""
        if spec.corpus == "real":
            rd = self.real_data()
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
            lr=sp.lr, grad_ckpt=bool(f2.get("grad_ckpt")) and lora,
            loss_scale=float(f2.get("loss_scale", 1.0)) if lora else 1.0,
            make_iv=lambda: make_intervention(self.model, sp, self.read_layer))
        meta = {"exploratory": True, "job": {"key": job.key, "cell": job.cell, "seed": job.seed,
                                             "model": job.model, "spec": asdict(sp)},
                "diag": diag, "tau": tau, "achieved_gate": diag["gate_mean_corpus"] if sp.gate else None,
                "read_layer": self.read_layer, "edit_layer": iv.edit_layer,
                "lora_layers": iv.lora_layers, "n_examples": len(ex),
                "frozen_sha": S.sha(self.frozen) if self.frozen else None,
                "revision": self.revision, "commit": self.commit, "smoke": R.SMOKE}
        if sp.corpus == "real":
            rr = self.real["rec"]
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


def status(frozen: dict | None) -> dict:
    out = {}
    for p in sorted({c.priority for c in all_cells()}):
        js = jobs(p)
        left = [j for j in js if not done(j, frozen) and not is_excluded(j)]
        out[str(p)] = {"jobs": len(js), "done": len(js) - len(left),
                       "excluded_trainings": sum(isinstance(j, XTrain) and is_excluded(j) for j in js),
                       "remaining_gpu_h": estimate(left)["gpu_hours"]}
    return out


def dry_run(frozen: dict | None, priority: int | None = None) -> dict:
    out = {}
    for p in sorted({c.priority for c in all_cells()}):
        if priority is not None and p != priority:
            continue
        js = jobs(p)
        left = [j for j in js if not done(j, frozen) and not is_excluded(j)]
        out[str(p)] = {"cells": [c.name for c in all_cells() if c.priority == p],
                       **estimate(js), "remaining": estimate(left)}
    tot = [j for p in out for j in jobs(int(p))]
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
    (1, "REF1 - core F1 task-only lr 1e-3 (sanity: same config, other seeds; unpaired)", "REF1",
     ("core", "F1", 1e-3), "welch"),
    (2, "R2 - R1: alignment on real data, F1", "R2", "R1", "paired"),
    (2, "R4 - R3: alignment on real data, F2", "R4", "R3", "paired"),
    (2, "R1 - REF1: real vs synthetic corpus, F1 task-only lr 1e-3", "R1", "REF1", "paired"),
    (2, "R3 - REF2: real vs synthetic corpus, F2 task-only lr 3e-4", "R3", "REF2", "paired"),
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
            os.path.exists(excluded_path(XTrain(MODEL, c.spec, s, c.name))) for s in SEEDS)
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
           "core_out": core_out, "cells": cells_out, "contrasts": con, "real": real}
    S.write_json(os.path.join(K.OUT, "NEXT_RESULTS.json"), out)
    with open(os.path.join(K.OUT, "NEXT_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(out))
    return out


def _f(x, d=3):
    return "-" if x is None else ("%.*f" % (d, x))


def to_markdown(out: dict) -> str:
    L = ["# Paper 2: next experiments (EXPLORATORY)", "",
         "**Exploratory, not pre-registered.** None of these cells enters the confirmatory "
         "analysis. Seeds %d-%d; qwen3b; bench v3 (66 tasks); confirmatory decoding and "
         "scoring. Collapsed run: neutral pass < %.2f. Directive joint-win = test pass AND "
         "mean LCOM4 strictly improves, under the directive prompt."
         % (out["seeds"][0], out["seeds"][-1], out["collapse_threshold"]), "",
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
    return "\n".join(L) + "\n"


# =========================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--priority", type=int, choices=[1, 2, 3])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--contamination", action="store_true")
    ap.add_argument("--core-out", help="confirmatory runs tree to READ for the core "
                    "comparators (default: the main checkout's runs/, via git)")
    a = ap.parse_args(argv)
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
        print(json.dumps(status(frozen), indent=1))
        return
    if a.dry_run:
        print(json.dumps(dry_run(frozen, a.priority), indent=1))
        return
    if a.report:
        core = a.core_out if a.core_out else default_core_out()
        res = report(frozen, core)
        print("[nextexp] wrote %s (core comparators from %s)"
              % (os.path.join(K.OUT, "NEXT_RESULTS.md"), core or "nowhere"), flush=True)
        return res
    js = jobs(a.priority)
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
