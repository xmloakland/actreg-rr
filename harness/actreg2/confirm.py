"""CONFIRMATORY REPLICATION of the per-model selection rule (paper 2, RQ2 and RQ3).

    python -m actreg2.confirm --dry-run                 # job counts and GPU-hours per stage
    python -m actreg2.confirm --preflight               # grad-checkpoint equivalence, 7B LoRA VRAM
    python -m actreg2.confirm --run-all --max-hours 90  # every model, every stage, resumable
    python -m actreg2.confirm --status
    python -m actreg2.confirm --report                  # writes <OUT>/CONFIRM_RESULTS.{md,json}

The rule was fixed (paper2/main.tex, Section 5.4; paper2/analysis/select_config.py) before
any run of this module. Nothing here re-uses a training run of the earlier studies: the
selection stage uses seeds 400-402, the test stage seeds 500-519, both disjoint from every
earlier seed. Output goes to ACTREG2_OUT, else `<repo>/runs_confirm`; the module refuses the
`runs` and `runs_next` trees.

Stages, per model (qwen3b, sc2_3b, granite3b, qwen7b; in that order):

  base      un-intervened model on all 66 tasks, both prompts
  select    small edit (F1 at the probe layer) and LoRA (F2, all layers), each plain and with
            ActReg; lr {1e-4, 3e-4, 1e-3}; lambda {1, 3, 10}; 3 seeds; scored on the 30
            VALIDATION tasks (the first 30 of bench v3), both prompts
  decide    CPU. A setting is SAFE if its mean validation neutral pass >= base - 0.05. Per
            approach the safe setting with the highest validation directive joint-win is
            selected (ties: smaller lambda, then lower lr). An approach with no safe setting
            takes its highest validation pass and is flagged.
  escalate  only if an edit approach has no safe single-edit setting: three rank-8 edits on
            the same grid; that approach is then selected over single and three edits
  layer     the selected ActReg (lambda, lr) with the single edit at 25/50/75 % of the depth
            (plain at every depth; ActReg only where the edit is not after the probe layer,
            because L_align has no gradient to a later edit); 3 seeds; validation tasks
  test      every approach at its selected setting, the sham at the selected edit + ActReg
            setting, and the setting transferred from qwen3b; 20 new seeds; scored on the 36
            TEST tasks (the last 36 of bench v3), both prompts

The decision of a model is written once to `<OUT>/<model>/selected.json` and never
recomputed, so a resumed queue cannot change a selection after test runs exist.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from . import config as K
from . import design as D
from . import nextexp as N
from . import run as R
from . import store as S

MODELS = ("qwen3b", "sc2_3b", "granite3b", "qwen7b")
SEEDS_SEL = [400, 401, 402]
SEEDS_TEST = list(range(500, 520))
LRS = (1e-4, 3e-4, 1e-3)
LAMS = (1.0, 3.0, 10.0)
N_VAL = 30                      # first 30 tasks of bench v3 = validation; last 36 = test
N_TASKS = 66
DELTA = 0.05                    # safety margin on validation neutral pass
COLLAPSE = 0.30
MIN_SEEDS = 2                   # a setting needs at least this many finite runs to be selectable
MULTI_HIDDEN = {"qwen3b": (16, 21, 26), "qwen7b": (14, 20, 26), "sc2_3b": (16, 22, 26),
                "granite3b": (6, 11, 16)}
DEPTHS = (0.25, 0.50, 0.75)
DEFAULT_OUT = os.path.join(K.REPO, "runs_confirm")
APPROACHES = ("edit_plain", "edit_actreg", "lora_plain", "lora_actreg")


# =========================================================================== jobs
@dataclass(frozen=True)
class CEval:
    """An evaluation on a part of the bench: "A" all 66 tasks, "V" validation, "T" test.
    Duck-types nextexp.XEval (model, arm, prompt, spec, cell, key, minutes)."""
    model: str
    arm: str
    prompt: str
    part: str
    spec: N.Spec | None = None
    cell: str = ""

    @property
    def key(self) -> str:
        arm = "base-%s" % self.model if self.arm == "base" else self.arm
        return "cf%s__%s__%s" % (self.part, arm, self.prompt)

    def minutes(self) -> float:
        fam = "base" if self.spec is None else self.spec.family
        frac = {"A": 1.0, "V": N_VAL / N_TASKS, "T": (N_TASKS - N_VAL) / N_TASKS}[self.part]
        return N.SEC_EVAL[fam] * frac * D.SIZE_FACTOR[self.model] / 60.0


def _lr(lr: float) -> str:
    return "%g" % lr


def single_spec(model: str, objective: str, lam: float, lr: float) -> N.Spec:
    return N.Spec("F1", objective, lam, lr, edit_layer=N.read_layer_of(model))


def multi_spec(model: str, objective: str, lam: float, lr: float) -> N.Spec:
    lays = tuple(N.hidden_to_layer(h) for h in MULTI_HIDDEN[model])
    return N.Spec("F1", objective, lam, lr, edit_layers=lays)


def lora_spec(objective: str, lam: float, lr: float) -> N.Spec:
    return N.Spec("F2", objective, lam, lr)


def grid(make) -> list:
    """[(name, spec)] of one family on the full grid: plain x lr, ActReg x lambda x lr."""
    out = [("T.lr%s" % _lr(lr), make("task", 0.0, lr)) for lr in LRS]
    out += [("P%g.lr%s" % (lam, _lr(lr)), make("probe", lam, lr)) for lam in LAMS for lr in LRS]
    return out


def select_cells(model: str) -> list:
    c = [("sel.edit." + n, s) for n, s in grid(lambda o, la, lr: single_spec(model, o, la, lr))]
    c += [("sel.lora." + n, s) for n, s in grid(lora_spec)]
    return c


def escalate_cells(model: str) -> list:
    return [("esc.edit3." + n, s) for n, s in grid(lambda o, la, lr: multi_spec(model, o, la, lr))]


def depth_layers(model: str) -> list:
    """[(fraction, decoder layer)] at 25/50/75 % of the depth, without the probe layer."""
    out = []
    for f in DEPTHS:
        lay = N.hidden_to_layer(max(1, int(round(f * N.N_LAYERS[model]))))
        if lay != N.read_layer_of(model) and lay not in [x for _, x in out]:
            out.append((f, lay))
    return out


def layer_cells(model: str, sel: dict) -> list:
    """Plain and ActReg edits at other depths, at the (lambda, lr) of the selected ActReg
    setting. The probe-layer references are the selection-stage cells (same seeds)."""
    a = sel["picks"].get("edit_actreg")
    if not a:
        return []
    lam, lr, read = a["lam"], a["lr"], N.read_layer_of(model)
    out = []
    for f, lay in depth_layers(model):
        out.append(("lay.%d.T" % lay, N.Spec("F1", "task", 0.0, lr, edit_layer=lay)))
        if lay <= read:
            out.append(("lay.%d.P" % lay, N.Spec("F1", "probe", lam, lr, edit_layer=lay)))
    return out


def spec_of_pick(model: str, p: dict, objective: str | None = None) -> N.Spec:
    obj = objective or p["objective"]
    if p["family"] == "F2":
        return lora_spec(obj, p["lam"], p["lr"])
    make = multi_spec if p["edits"] == 3 else single_spec
    return make(model, obj, p["lam"], p["lr"])


def test_cells(model: str, sel: dict, sel_primary: dict | None) -> list:
    out, picks = [], sel["picks"]
    for a in APPROACHES:
        if picks.get(a):
            out.append(("test." + a, spec_of_pick(model, picks[a])))
    if picks.get("edit_actreg"):
        out.append(("test.edit_sham", spec_of_pick(model, picks["edit_actreg"], "sham")))
    if model != K.PRIMARY_MODEL and sel_primary and sel_primary["picks"].get("edit_actreg"):
        p = sel_primary["picks"]["edit_actreg"]
        tr = single_spec(model, "probe", p["lam"], p["lr"])
        if tr not in [s for _, s in out]:
            out.append(("test.edit_transferred", tr))
    return out


def supplement_cells(model: str) -> list:
    """ADDITIONS made after the first results, NOT part of the design fixed in advance, and
    reported as such. Test seeds, test tasks.
      sc2_3b  the sham at the setting transferred from qwen3b (the transferred setting beat
              the prompt alone; without its sham the direction cannot be assessed)
      qwen7b  three edits with ActReg, and its sham. The rule escalates an approach only
              when it has no safe single-edit setting; on qwen7b one single-edit ActReg
              setting equals the base model (0.20) and so blocked the escalation. The
              three-edit setting is chosen by the same rule among the three-edit settings."""
    out = []
    if model == "sc2_3b":
        prim = load_selected(K.PRIMARY_MODEL)
        if prim and prim["picks"].get("edit_actreg"):
            pk = prim["picks"]["edit_actreg"]
            out.append(("supp.edit_transferred_sham", single_spec(model, "sham", pk["lam"], pk["lr"])))
    if model == "qwen7b":
        sel = load_selected(model)
        if sel:
            rows = [r for r in sel["settings"] if r["family"] == "F1" and r["edits"] == 3
                    and r["objective"] == "probe"]
            pk = pick(rows)
            if pk:
                out.append(("supp.edit3_actreg", multi_spec(model, "probe", pk["lam"], pk["lr"])))
                out.append(("supp.edit3_sham", multi_spec(model, "sham", pk["lam"], pk["lr"])))
    return out


def base_jobs(model: str) -> list:
    return [CEval(model, "base", pr, "A", None, "base") for pr in ("neutral", "directive")]


def stage_jobs(model: str, cells: list, seeds: list, part: str) -> list:
    """Seed-major: the trainings of seed s, then their evaluations."""
    out = []
    for s in seeds:
        trs = [N.XTrain(model, sp, s, name) for name, sp in cells]
        out += trs
        for t in trs:
            out += [CEval(model, t.key, pr, part, t.spec, t.cell) for pr in ("neutral", "directive")]
    return out


def estimate(js: list) -> dict:
    return {"train": sum(isinstance(j, N.XTrain) for j in js),
            "eval": sum(isinstance(j, CEval) for j in js),
            "gpu_hours": round(sum(j.minutes() for j in js) / 60.0, 1)}


# =========================================================================== storage
def resolve_out() -> str:
    out = os.path.abspath(os.environ.get("ACTREG2_OUT") or DEFAULT_OUT)
    if os.path.basename(os.path.normpath(out)).lower() in ("runs", "runs_next"):
        raise SystemExit("REFUSING: %s holds earlier runs; the confirmatory replication writes "
                         "to its own tree (default %s)" % (out, DEFAULT_OUT))
    K.OUT = out
    return out


def selected_path(model: str) -> str:
    return os.path.join(S.mdir(model, ""), "selected.json")


def infeasible_path(model: str, family: str) -> str:
    return os.path.join(S.mdir(model, ""), "infeasible__%s.json" % family)


def ckpt_path(model: str) -> str:
    return os.path.join(S.mdir(model, ""), "f2_grad_ckpt.json")


def infeasible(job) -> bool:
    sp = job.spec
    return sp is not None and os.path.exists(infeasible_path(job.model, sp.family))


def pending(js: list, frozen) -> list:
    return [j for j in js if not N.done(j, frozen) and not N.is_excluded(j) and not infeasible(j)]


# =========================================================================== session
class ConfirmSession(N.NextSession):
    """NextSession with part-of-bench evaluation and a per-model gradient-checkpoint switch."""

    def use(self, model_key: str):
        super().use(model_key)
        self.force_grad_ckpt = os.path.exists(ckpt_path(model_key))

    def part_tasks(self, part: str) -> list:
        if R.SMOKE:
            return {"A": self.tasks, "V": self.tasks[:2], "T": self.tasks[2:]}[part]
        if len(self.tasks) != N_TASKS:
            raise SystemExit("REFUSING: %d bench tasks, the split assumes %d"
                             % (len(self.tasks), N_TASKS))
        return {"A": self.tasks, "V": self.tasks[:N_VAL], "T": self.tasks[N_VAL:]}[part]

    def eval_x(self, job) -> dict:
        self.use(job.model)
        full = self.tasks
        self.tasks = self.part_tasks(job.part)
        try:
            return super().eval_x(job)
        finally:
            self.tasks = full


def _is_oom(e: BaseException) -> bool:
    import torch
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def _free():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_guarded(session: ConfirmSession, j: N.XTrain) -> str:
    """'ok', 'excluded' (non-finite) or 'infeasible' (out of memory even with gradient
    checkpointing; recorded per model and family, and every job of that family is skipped)."""
    from .trainer import NonFiniteError
    for attempt in (0, 1):
        try:
            session.train_x(j)
            return "ok"
        except NonFiniteError as e:
            N._exclude(j, e)
            return "excluded"
        except RuntimeError as e:
            if not _is_oom(e):
                raise
            msg = str(e)[:300]
            _free()
            if j.spec.family == "F2" and attempt == 0 and not session.force_grad_ckpt:
                S.write_json(ckpt_path(j.model), {"model": j.model, "first_oom_job": j.key,
                                                  "error": msg})
                session.force_grad_ckpt = True
                print("[confirm] OOM in %s; retrying %s LoRA with gradient checkpointing"
                      % (j.key, j.model), flush=True)
                continue
            S.write_json(infeasible_path(j.model, j.spec.family),
                         {"model": j.model, "family": j.spec.family, "job": j.key, "error": msg})
            S.ledger({"kind": "cf_infeasible", "model": j.model, "family": j.spec.family,
                      "job": j.key})
            print("[confirm] INFEASIBLE: %s %s does not fit in memory; skipped" %
                  (j.model, j.spec.family), flush=True)
            return "infeasible"
    return "infeasible"


class Budget:
    def __init__(self, hours: float | None):
        self.t0, self.hours = time.time(), hours

    def allows(self, job) -> bool:
        return self.hours is None or \
            (time.time() - self.t0) / 3600 + job.minutes() / 60 <= self.hours


def execute(js: list, session: ConfirmSession, budget: Budget) -> bool:
    """Run the pending jobs in order. False if the budget stopped the queue."""
    fz = session.frozen or None
    for j in pending(js, fz):
        if N.is_excluded(j) or infeasible(j):
            continue
        if not budget.allows(j):
            print("[confirm] budget reached; stopping cleanly before %s" % j.key, flush=True)
            return False
        if isinstance(j, N.XTrain):
            train_guarded(session, j)
        else:
            t = N.train_of(j)
            if t is not None and not N.done(t, fz):
                continue
            session.eval_x(j)
    return True


# =========================================================================== outcomes
def run_outcome(job: CEval) -> dict | None:
    """{pass, joint} of one stored evaluation, or None."""
    path = N.cell_path(job)
    if not os.path.exists(path):
        return None
    c = S.read_json(path)
    if c["meta"].get("smoke") and not R.SMOKE:
        raise SystemExit("REFUSING: smoke cell %s" % job.key)
    recs = c["recs"]
    return {"pass": float(np.mean([r["test_pass"] for r in recs])),
            "joint": float(np.mean([r["joint"] for r in recs])), "n_tasks": len(recs)}


def base_outcomes(model: str) -> dict | None:
    """Base model on V and T: neutral pass, directive pass, directive joint-win."""
    out = {}
    for pr in ("neutral", "directive"):
        path = N.cell_path(CEval(model, "base", pr, "A"))
        if not os.path.exists(path):
            return None
        recs = S.read_json(path)["recs"]
        nv = 2 if R.SMOKE else N_VAL
        for part, rs in (("V", recs[:nv]), ("T", recs[nv:])):
            out["%s_%s_pass" % (part, pr)] = float(np.mean([r["test_pass"] for r in rs]))
            out["%s_%s_joint" % (part, pr)] = float(np.mean([r["joint"] for r in rs]))
    return out


def cell_runs(model: str, spec: N.Spec, seeds: list, part: str) -> dict:
    """{seed: {"neutral": outcome, "directive": outcome}} over the runs that have both."""
    out = {}
    for s in seeds:
        t = N.XTrain(model, spec, s)
        o = {pr: run_outcome(CEval(model, t.key, pr, part, spec)) for pr in ("neutral", "directive")}
        if o["neutral"] is not None and o["directive"] is not None:
            out[s] = o
    return out


def setting_row(model: str, name: str, spec: N.Spec, base_v: float) -> dict | None:
    runs = cell_runs(model, spec, SEEDS_SEL, "V")
    if len(runs) < MIN_SEEDS:
        return None
    vp = float(np.mean([r["neutral"]["pass"] for r in runs.values()]))
    vj = float(np.mean([r["directive"]["joint"] for r in runs.values()]))
    return {"cell": name, "family": spec.family, "objective": spec.objective, "lam": spec.lam,
            "lr": spec.lr, "edits": 3 if spec.edit_layers else 1, "n": len(runs),
            "V_neutral_pass": vp, "V_directive_joint": vj, "safe": bool(vp >= base_v - DELTA)}


def pick(rows: list) -> dict | None:
    """The rule. Safe settings first: highest validation directive joint-win, ties to the
    smaller lambda and then the lower lr. No safe setting: highest validation neutral pass,
    flagged."""
    if not rows:
        return None
    safe = [r for r in rows if r["safe"]]
    if safe:
        best = max(safe, key=lambda r: (round(r["V_directive_joint"], 6), -r["lam"], -r["lr"]))
        return {**best, "selected_as": "safe", "n_settings": len(rows), "n_safe": len(safe)}
    best = max(rows, key=lambda r: (round(r["V_neutral_pass"], 6), -r["lam"], -r["lr"]))
    return {**best, "selected_as": "no safe setting", "n_settings": len(rows), "n_safe": 0}


def decide(model: str, with_escalation: bool) -> dict:
    """Apply the rule to the stored selection cells of one model. Pure reading."""
    base = base_outcomes(model)
    if base is None:
        raise SystemExit("decide(%s): the base cells are missing" % model)
    bv = base["V_neutral_pass"]
    rows = [r for n, s in select_cells(model) if (r := setting_row(model, n, s, bv))]
    esc = [r for n, s in escalate_cells(model) if (r := setting_row(model, n, s, bv))] \
        if with_escalation else []
    groups = {"edit_plain": ("F1", "task"), "edit_actreg": ("F1", "probe"),
              "lora_plain": ("F2", "task"), "lora_actreg": ("F2", "probe")}
    picks, need = {}, []
    for a, (fam, obj) in groups.items():
        cand = [r for r in rows if r["family"] == fam and r["objective"] == obj]
        p = pick(cand)
        if fam == "F1" and (p is None or p["selected_as"] != "safe"):
            need.append(a)
            cand3 = cand + [r for r in esc if r["objective"] == obj]
            if with_escalation:
                p = pick(cand3)
        picks[a] = p
    return {"model": model, "base": base, "delta": DELTA, "seeds": SEEDS_SEL,
            "settings": rows + esc, "picks": picks, "escalation_needed_for": need,
            "escalated": bool(with_escalation and need),
            "infeasible": [f for f in ("F1", "F2") if os.path.exists(infeasible_path(model, f))]}


def load_selected(model: str) -> dict | None:
    p = selected_path(model)
    return S.read_json(p) if os.path.exists(p) else None


# =========================================================================== orchestration
def run_model(model: str, session: ConfirmSession, budget: Budget) -> bool:
    fz = session.frozen or None
    if not execute(base_jobs(model), session, budget):
        return False
    sel = load_selected(model)
    if sel is None:
        if not execute(stage_jobs(model, select_cells(model), SEEDS_SEL, "V"), session, budget):
            return False
        d = decide(model, with_escalation=False)
        if d["escalation_needed_for"]:
            print("[confirm] %s: no safe single edit for %s; running three edits"
                  % (model, d["escalation_needed_for"]), flush=True)
            if not execute(stage_jobs(model, escalate_cells(model), SEEDS_SEL, "V"),
                           session, budget):
                return False
            d = decide(model, with_escalation=True)
        d["frozen_sha"] = S.sha(fz) if fz else None
        d["decided_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        S.write_json(selected_path(model), d)
        S.ledger({"kind": "cf_selected", "model": model,
                  "picks": {a: (p and {k: p[k] for k in ("lam", "lr", "edits", "selected_as")})
                            for a, p in d["picks"].items()}})
        sel = d
        print("[confirm] %s selected: %s" % (model, json.dumps(
            {a: (p and [p["lam"], p["lr"], p["edits"], p["selected_as"]])
             for a, p in sel["picks"].items()})), flush=True)
    prim = sel if model == K.PRIMARY_MODEL else load_selected(K.PRIMARY_MODEL)
    if not execute(stage_jobs(model, test_cells(model, sel, prim), SEEDS_TEST, "T"),
                   session, budget):
        return False
    return execute(stage_jobs(model, layer_cells(model, sel), SEEDS_SEL, "V"), session, budget)


def run_all(frozen: dict, max_hours: float | None, models=MODELS) -> int:
    session, budget = ConfirmSession(frozen), Budget(max_hours)
    for m in models:
        ok = run_model(m, session, budget)
        try:
            report(frozen)
        except Exception as e:                       # a report bug must not stop the queue
            print("[confirm] report failed: %r" % (e,), flush=True)
        if not ok:
            return 3
    print("[confirm] ALL DONE", flush=True)
    return 0


def dry_run(frozen) -> dict:
    """Upper bound: the test stage is costed with every approach, sham and transfer."""
    out, tot = {}, 0.0
    for m in MODELS:
        sel = load_selected(m)
        fake = {"picks": {a: {"family": "F2" if a.startswith("lora") else "F1", "edits": 1,
                              "objective": "probe" if a.endswith("actreg") else "task",
                              "lam": 3.0 if a.endswith("actreg") else 0.0, "lr": 3e-4}
                          for a in APPROACHES}}
        prim = {"picks": {"edit_actreg": {"lam": 1.0, "lr": 1e-4}}}
        st = {"base": base_jobs(m),
              "select": stage_jobs(m, select_cells(m), SEEDS_SEL, "V"),
              "escalate (if needed)": stage_jobs(m, escalate_cells(m), SEEDS_SEL, "V"),
              "layer": stage_jobs(m, layer_cells(m, sel or fake), SEEDS_SEL, "V"),
              "test": stage_jobs(m, test_cells(m, sel or fake, load_selected(K.PRIMARY_MODEL)
                                               or prim), SEEDS_TEST, "T")}
        out[m] = {k: {**estimate(v), "remaining": estimate(pending(v, frozen))["gpu_hours"]}
                  for k, v in st.items()}
        tot += sum(v["gpu_hours"] for v in out[m].values())
    out["total_gpu_hours_upper_bound"] = round(tot, 1)
    return out


# =========================================================================== preflight
def preflight(frozen: dict) -> dict:
    """(1) On qwen3b, a LoRA + ActReg run with and without gradient checkpointing must give
    the same adapter (so the 7B fallback does not change the method). (2) One LoRA + ActReg
    training on qwen7b, to learn whether it fits and in which mode. Writes preflight.json;
    its adapters are not saved."""
    import torch
    from .trainer import train_one
    s = ConfirmSession(frozen)
    out = {}
    sp = lora_spec("probe", 3.0, 3e-4)

    def one(ckpt: bool, steps: int):
        ex, gates, _ = s._data(sp)
        iv, diag = train_one(s.model, ex, gates, s.probe, family="F2", objective="probe",
                             lam=sp.lam, seed=999, steps=steps, lr=sp.lr, grad_ckpt=ckpt,
                             make_iv=lambda: N.make_intervention(s.model, sp, s.read_layer))
        flat = iv.flat().float().cpu()
        del iv
        _free()
        return flat, diag

    s.use("qwen3b")
    a, da = one(False, 20)
    b, db = one(True, 20)
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    out["ckpt_equivalence_qwen3b"] = {
        "cosine": cos, "rel_diff": float((a - b).norm() / a.norm()),
        "vram_plain_gb": da["vram_gb"], "vram_ckpt_gb": db["vram_gb"],
        "l_align_tail": [da["l_align_tail"], db["l_align_tail"]], "ok": cos > 0.999}
    s.use("qwen7b")
    for ckpt in (False, True):
        try:
            _, d = one(ckpt, 20)
            out["qwen7b_lora_%s" % ("ckpt" if ckpt else "plain")] = {
                "fits": True, "vram_gb": d["vram_gb"], "sec_20_steps": d["sec"]}
        except RuntimeError as e:
            if not _is_oom(e):
                raise
            _free()
            out["qwen7b_lora_%s" % ("ckpt" if ckpt else "plain")] = {"fits": False}
    S.write_json(os.path.join(K.OUT, "preflight.json"), out)
    return out


# =========================================================================== report
def _paired(a: dict, b: dict) -> dict:
    from scipy import stats
    common = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in common], float)
    n = len(d)
    if n < 2:
        return {"n": n}
    m, sd = float(d.mean()), float(d.std(ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    p = 1.0 if sd == 0 and m == 0 else (0.0 if sd == 0 else float(stats.ttest_1samp(d, 0.0).pvalue))
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h, "p": p,
            "n_positive": int((d > 0).sum()), "dz": (m / sd if sd > 0 else None)}


def _vs_const(a: dict, c: float) -> dict:
    return _paired(a, {s: c for s in a})


def holm(ps: dict) -> dict:
    """{name: Holm-adjusted p} over the non-missing tests."""
    items = sorted(((n, p) for n, p in ps.items() if p is not None), key=lambda x: x[1])
    out, m, run = {}, len(items), 0.0
    for i, (n, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[n] = run
    return out


def test_summary(model: str, sel: dict, prim: dict | None) -> dict:
    out = {}
    for name, spec in test_cells(model, sel, prim) + supplement_cells(model):
        runs = cell_runs(model, spec, SEEDS_TEST, "T")
        if not runs:
            continue
        npass = {s: r["neutral"]["pass"] for s, r in runs.items()}
        out[name[5:] if name.startswith("test.") else name] = {
            "spec": {"family": spec.family, "objective": spec.objective, "lam": spec.lam,
                     "lr": spec.lr, "edits": 3 if spec.edit_layers else 1},
            "n": len(runs), "T_neutral_pass": float(np.mean(list(npass.values()))),
            "T_neutral_pass_sd": float(np.std(list(npass.values()), ddof=1)) if len(runs) > 1 else None,
            "n_collapsed": int(sum(v < COLLAPSE for v in npass.values())),
            "T_neutral_joint": float(np.mean([r["neutral"]["joint"] for r in runs.values()])),
            "T_directive_pass": float(np.mean([r["directive"]["pass"] for r in runs.values()])),
            "T_directive_joint": float(np.mean([r["directive"]["joint"] for r in runs.values()])),
            "runs": {"neutral_pass": npass,
                     "directive_joint": {s: r["directive"]["joint"] for s, r in runs.items()},
                     "directive_pass": {s: r["directive"]["pass"] for s, r in runs.items()}}}
    return out


def layer_summary(model: str, sel: dict) -> list:
    a = sel["picks"].get("edit_actreg")
    if not a:
        return []
    read = N.read_layer_of(model)
    rows = [("probe layer", read, single_spec(model, "task", 0.0, a["lr"]),
             single_spec(model, "probe", a["lam"], a["lr"]))]
    for f, lay in depth_layers(model):
        rows.append(("%d%% depth" % round(100 * f), lay,
                     N.Spec("F1", "task", 0.0, a["lr"], edit_layer=lay),
                     N.Spec("F1", "probe", a["lam"], a["lr"], edit_layer=lay) if lay <= read else None))
    out = []
    for label, lay, sp_t, sp_p in rows:
        rec = {"where": label, "decoder_layer": lay, "hidden_index": lay + 1}
        for tag, sp in (("plain", sp_t), ("actreg", sp_p)):
            runs = cell_runs(model, sp, SEEDS_SEL, "V") if sp is not None else {}
            rec[tag] = None if not runs else {
                "n": len(runs),
                "V_neutral_pass": float(np.mean([r["neutral"]["pass"] for r in runs.values()])),
                "V_directive_joint": float(np.mean([r["directive"]["joint"] for r in runs.values()]))}
        out.append(rec)
    return out


def build_report(frozen) -> dict:
    out = {"design": {"models": MODELS, "seeds_select": SEEDS_SEL, "seeds_test": SEEDS_TEST,
                      "lrs": LRS, "lambdas": LAMS, "delta": DELTA, "n_val": N_VAL,
                      "n_test": N_TASKS - N_VAL, "collapse": COLLAPSE},
           "models": {}, "primary": {}}
    prim, ps = load_selected(K.PRIMARY_MODEL), {}
    for m in MODELS:
        sel = load_selected(m)
        if sel is None:
            continue
        ts = test_summary(m, sel, prim)
        base = sel["base"]
        rp = lambda k: ts[k]["runs"]["neutral_pass"] if k in ts else {}
        rj = lambda k: ts[k]["runs"]["directive_joint"] if k in ts else {}
        con = {}
        for name, a, b in (("actreg_minus_plain_edit", "edit_actreg", "edit_plain"),
                           ("actreg_minus_plain_lora", "edit_actreg", "lora_plain"),
                           ("actreg_minus_sham", "edit_actreg", "edit_sham"),
                           ("own_minus_transferred", "edit_actreg", "edit_transferred"),
                           ("lora_actreg_minus_lora_plain", "lora_actreg", "lora_plain"),
                           ("SUPP_transferred_minus_its_sham", "edit_transferred",
                            "supp.edit_transferred_sham"),
                           ("SUPP_edit3_actreg_minus_plain_edit", "supp.edit3_actreg", "edit_plain"),
                           ("SUPP_edit3_actreg_minus_plain_lora", "supp.edit3_actreg", "lora_plain"),
                           ("SUPP_edit3_actreg_minus_edit3_sham", "supp.edit3_actreg",
                            "supp.edit3_sham")):
            if a in ts and b in ts:
                con[name] = {"T_neutral_pass": _paired(rp(a), rp(b)),
                             "T_directive_joint": _paired(rj(a), rj(b))}
        for a in ts:
            con["%s_vs_base" % a] = {
                "T_neutral_pass": _vs_const(rp(a), base["T_neutral_pass"]),
                "T_directive_joint_vs_prompt_only": _vs_const(rj(a), base["T_directive_joint"])}
            lo = con["%s_vs_base" % a]["T_neutral_pass"].get("lo")
            con["%s_vs_base" % a]["non_inferior_margin_0.05"] = (None if lo is None
                                                                 else bool(lo > -DELTA))
        for name in ("actreg_minus_plain_edit", "actreg_minus_plain_lora"):
            ps["%s.%s" % (m, name)] = con.get(name, {}).get("T_neutral_pass", {}).get("p")
        out["models"][m] = {"selected": sel, "test": ts, "contrasts": con,
                            "layer_check": layer_summary(m, sel)}
    adj = holm(ps)
    out["primary"] = {k: {"p": ps[k], "p_holm": adj.get(k),
                          "significant": (adj[k] < 0.05) if k in adj else None} for k in ps}
    return out


def _f(x, d=3):
    return "-" if x is None else "%.*f" % (d, x)


def _ci(c: dict) -> str:
    if not c or c.get("mean") is None:
        return "-"
    return "%+.3f [%+.3f, %+.3f], n=%d, p=%.2g" % (c["mean"], c["lo"], c["hi"], c["n"], c["p"])


def to_markdown(o: dict) -> str:
    d = o["design"]
    L = ["# Paper 2: confirmatory replication of the selection rule", "",
         "Rule fixed before these runs. Selection: seeds %d-%d, %d validation tasks. Test: seeds "
         "%d-%d, %d test tasks. Safe = validation neutral pass >= base - %.2f. Collapsed run: "
         "test neutral pass < %.2f." % (d["seeds_select"][0], d["seeds_select"][-1], d["n_val"],
                                        d["seeds_test"][0], d["seeds_test"][-1], d["n_test"],
                                        d["delta"], d["collapse"]), ""]
    for m, r in o["models"].items():
        sel, b = r["selected"], r["selected"]["base"]
        L += ["## %s" % m, "",
              "Base: V neutral pass %s, T neutral pass %s; V directive joint %s, T directive "
              "joint %s, T directive pass %s. Escalated to three edits: %s. Infeasible: %s." % (
                  _f(b["V_neutral_pass"]), _f(b["T_neutral_pass"]), _f(b["V_directive_joint"]),
                  _f(b["T_directive_joint"]), _f(b["T_directive_pass"]),
                  "yes (%s)" % ", ".join(sel["escalation_needed_for"]) if sel["escalated"] else "no",
                  ", ".join(sel["infeasible"]) or "none"), "",
              "### Selection (validation tasks)", "",
              "| family | objective | edits | lambda | lr | n | V neutral pass | V directive "
              "joint | safe |", "|---|---|---|---|---|---|---|---|---|"]
        for s in sel["settings"]:
            L.append("| %s | %s | %d | %g | %g | %d | %s | %s | %s |" % (
                s["family"], s["objective"], s["edits"], s["lam"], s["lr"], s["n"],
                _f(s["V_neutral_pass"]), _f(s["V_directive_joint"]), "yes" if s["safe"] else "-"))
        L += ["", "| approach | selected | lambda | lr | edits | safe settings | V neutral pass "
              "| V directive joint |", "|---|---|---|---|---|---|---|---|"]
        for a, p in sel["picks"].items():
            if p:
                L.append("| %s | %s | %g | %g | %d | %d of %d | %s | %s |" % (
                    a, p["selected_as"], p["lam"], p["lr"], p["edits"], p["n_safe"],
                    p["n_settings"], _f(p["V_neutral_pass"]), _f(p["V_directive_joint"])))
            else:
                L.append("| %s | not available | - | - | - | - | - | - |" % a)
        L += ["", "### Test (36 test tasks)", "",
              "| condition | lambda | lr | edits | n | T neutral pass (SD) | collapsed | T "
              "directive pass | T directive joint |", "|---|---|---|---|---|---|---|---|---|",
              "| base / prompt only | - | - | - | - | %s | - | %s | %s |" % (
                  _f(b["T_neutral_pass"]), _f(b["T_directive_pass"]), _f(b["T_directive_joint"]))]
        for a, t in r["test"].items():
            sp = t["spec"]
            L.append("| %s | %g | %g | %d | %d | %s (%s) | %d | %s | %s |" % (
                a, sp["lam"], sp["lr"], sp["edits"], t["n"], _f(t["T_neutral_pass"]),
                _f(t["T_neutral_pass_sd"]), t["n_collapsed"], _f(t["T_directive_pass"]),
                _f(t["T_directive_joint"])))
        L += ["", "| contrast | T neutral pass | T directive joint |", "|---|---|---|"]
        for name, c in r["contrasts"].items():
            if name.endswith("_vs_base"):
                L.append("| %s | %s; non-inferior: %s | vs prompt only: %s |" % (
                    name, _ci(c["T_neutral_pass"]), c["non_inferior_margin_0.05"],
                    _ci(c["T_directive_joint_vs_prompt_only"])))
            else:
                L.append("| %s | %s | %s |" % (name, _ci(c["T_neutral_pass"]),
                                               _ci(c["T_directive_joint"])))
        if r["layer_check"]:
            L += ["", "### Layer check (validation tasks, selected ActReg lambda and lr)", "",
                  "| edit at | decoder layer | plain: V pass / V joint | ActReg: V pass / V joint |",
                  "|---|---|---|---|"]
            for x in r["layer_check"]:
                g = lambda v: "-" if not v else "%s / %s (n=%d)" % (
                    _f(v["V_neutral_pass"]), _f(v["V_directive_joint"]), v["n"])
                L.append("| %s | %d | %s | %s |" % (x["where"], x["decoder_layer"],
                                                    g(x["plain"]), g(x["actreg"])))
        L.append("")
    L += ["## Primary tests (test neutral pass, paired over seeds, Holm over the family)", "",
          "| test | p | Holm p | significant |", "|---|---|---|---|"]
    for k, v in o["primary"].items():
        L.append("| %s | %s | %s | %s |" % (
            k, "-" if v["p"] is None else "%.3g" % v["p"],
            "-" if v["p_holm"] is None else "%.3g" % v["p_holm"], v["significant"]))
    return "\n".join(L) + "\n"


def report(frozen) -> dict:
    o = build_report(frozen)
    S.write_json(os.path.join(K.OUT, "CONFIRM_RESULTS.json"), o)
    with open(os.path.join(K.OUT, "CONFIRM_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(to_markdown(o))
    return o


# =========================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--models", nargs="+", choices=MODELS)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--supplement", action="store_true",
                    help="run the post hoc additions (supplement_cells); not part of the design")
    a = ap.parse_args(argv)
    out = resolve_out()
    print("[confirm] CONFIRMATORY REPLICATION; output %s" % out, flush=True)
    frozen = D.load_frozen(required=not (a.dry_run or a.status or a.report))
    if a.dry_run or a.status:
        print(json.dumps(dry_run(frozen), indent=1))
        return
    if a.report:
        report(frozen)
        print("[confirm] wrote %s" % os.path.join(K.OUT, "CONFIRM_RESULTS.md"))
        return
    if a.preflight:
        print(json.dumps(preflight(frozen), indent=1))
        return
    if a.supplement:
        session, budget = ConfirmSession(frozen), Budget(a.max_hours)
        ok = True
        for m in (tuple(a.models) if a.models else MODELS):
            cells = supplement_cells(m)
            if cells:
                ok = execute(stage_jobs(m, cells, SEEDS_TEST, "T"), session, budget) and ok
        report(frozen)
        sys.exit(0 if ok else 3)
    if a.run_all:
        sys.exit(run_all(frozen, a.max_hours, tuple(a.models) if a.models else MODELS))
    ap.error("nothing to do")


if __name__ == "__main__":
    main()
