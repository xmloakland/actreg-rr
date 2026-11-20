"""Independent configuration of one and three edits, and an insulated test of the selection rules.

Design: protocol/INDEP_DESIGN.md (frozen before any run). Output: <repo>/indep_runs (or ACTREG2_OUT,
never `runs` or `runs_next`). Resumable: a finished training or evaluation is never repeated, and
the decision of a model is written once to <out>/<model>/selected.json.

    python -m actreg2.indep --dry-run
    python -m actreg2.indep --run [--models ...] [--max-hours N]
    python -m actreg2.indep --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from . import config as K

DEFAULT_OUT = os.path.join(K.REPO, "indep_runs")
_out = os.path.abspath(os.environ.get("ACTREG2_OUT") or DEFAULT_OUT)
if os.path.basename(os.path.normpath(_out)).lower() in ("runs", "runs_next", "runs_confirm",
                                                       "runs_confirm2"):
    raise SystemExit("REFUSING: %s holds earlier runs" % _out)
K.OUT = _out

from . import confirm as C          # noqa: E402  (after K.OUT is set)
from . import design as D           # noqa: E402
from . import nextexp as N          # noqa: E402
from . import store as S            # noqa: E402

sys.path.insert(0, os.path.join(K.REPO, "harness", "analysis"))
import rule_compare_rules as RR     # noqa: E402

MODELS = C.MODELS
SEEDS = [800, 801, 802]
LRS, LAMS = C.LRS, C.LAMS
N_VAL, DELTA = C.N_VAL, C.DELTA
RULES = ["R-proposed", "R-rewrite", "R-safety", "R-usefulness", "R-lowlr", "R-lowlr-safe", "R-loss"]
GROUPS = ("edit3_plain", "edit3_actreg")          # amendment A1: three edits only
KSEEDS = [800, 801]                                 # amendment A1: number-of-edits sweep
KGROUPS = ("edit3_actreg",)                         # amendment A3: sweep on the regularized group
K_HIDDEN = {  # number of edits -> hidden indices, same spacing, ending at the probe layer
    "qwen3b": {2: (21, 26), 4: (11, 16, 21, 26)},
    "sc2_3b": {2: (22, 26), 4: (10, 16, 22, 26)},
    "granite3b": {2: (11, 16), 4: (1, 6, 11, 16)},
    "qwen7b": {2: (20, 26), 4: (8, 14, 20, 26)},
}


# =========================================================================== cells
def k_spec(model: str, k: int, objective: str, lam: float, lr: float) -> N.Spec:
    if k == 1:
        return C.single_spec(model, objective, lam, lr)
    if k == 3:
        return C.multi_spec(model, objective, lam, lr)
    lays = tuple(N.hidden_to_layer(h) for h in K_HIDDEN[model][k])
    return N.Spec("F1", objective, lam, lr, edit_layers=lays)


def group_cells(model: str) -> dict:
    """group -> [(name, spec)] on the full grid."""
    out = {}
    for k in (1, 3):
        g = C.grid(lambda o, la, lr, k=k: k_spec(model, k, o, la, lr))
        out["edit%d_plain" % k] = [("e%d.%s" % (k, n), s) for n, s in g if s.objective == "task"]
        out["edit%d_actreg" % k] = [("e%d.%s" % (k, n), s) for n, s in g if s.objective == "probe"]
    return out


def all_cells(model: str) -> list:
    """The candidates of the study's groups (three edits, plain and regularized)."""
    return [c for g in GROUPS for c in group_cells(model)[g]]


def grid_cells(model: str) -> list:
    """Every grid cell of one and three edits (names resolvable for the sweep)."""
    gc = group_cells(model)
    return [c for g in gc for c in gc[g]]


# =========================================================================== outcomes
def _recs(model: str, arm: str, prompt: str, part: str, spec) -> list | None:
    path = N.cell_path(C.CEval(model, arm, prompt, part, spec))
    return S.read_json(path)["recs"] if os.path.exists(path) else None


def base_parts(model: str) -> dict | None:
    """{prompt: (V recs, T recs)} of the base model."""
    out = {}
    for pr in ("neutral", "directive"):
        r = _recs(model, "base", pr, "A", None)
        if r is None:
            return None
        out[pr] = (r[:N_VAL], r[N_VAL:])
    return out


def _loss(t: N.XTrain) -> float:
    p = N.sidecar(t)
    if not os.path.exists(p):
        return float("nan")
    m = S.read_json(p)
    d = m.get("diag") if isinstance(m.get("diag"), dict) else {}
    v = d.get("loss_final", m.get("loss_final"))
    return float(v) if v is not None else float("nan")


def run_metrics(model: str, spec, seed: int, base: dict, part: str) -> dict | None:
    """One run's outcomes on V or T: neutral pass, directive joint-win, unchanged share."""
    t = N.XTrain(model, spec, seed)
    n = _recs(model, t.key, "neutral", part, spec)
    d = _recs(model, t.key, "directive", part, spec)
    if n is None or d is None:
        return None
    bn = base["neutral"][0 if part == "V" else 1]
    same = np.mean([a["gen"].strip() == b["gen"].strip() for a, b in zip(n, bn)])
    red = [r["mean_red"] for r in d if r["test_pass"] and r["mean_red"] is not None]
    return {"pass": float(np.mean([r["test_pass"] for r in n])),
            "joint": float(np.mean([r["joint"] for r in d])), "unchanged": float(same),
            "red_sum": float(sum(red)), "red_n": len(red), "loss": _loss(t)}


def summary(model: str, name: str, spec, base: dict, with_t: bool, seeds=None) -> dict | None:
    """A candidate in the form rule_compare_rules expects (V means, optional T means)."""
    seeds = seeds or SEEDS
    v = [m for s in seeds if (m := run_metrics(model, spec, s, base, "V"))]
    if len(v) < len(seeds):
        return None
    losses = np.array([m["loss"] for m in v])
    out = {"key": name, "lam": spec.lam, "lr": spec.lr, "three": bool(spec.edit_layers),
           "layers": spec.locus, "fam": spec.tag, "n": len(v),
           "V_neutral": float(np.mean([m["pass"] for m in v])),
           "V_directive": float(np.mean([m["joint"] for m in v])),
           "V_unchanged": float(np.mean([m["unchanged"] for m in v])),
           "loss": float(losses[np.isfinite(losses)].mean()) if np.isfinite(losses).any()
           else float("nan")}
    if with_t:
        t = [m for s in seeds if (m := run_metrics(model, spec, s, base, "T"))]
        if len(t) == len(seeds):
            rn = sum(m["red_n"] for m in t)
            out.update({"T_neutral": float(np.mean([m["pass"] for m in t])),
                        "T_directive": float(np.mean([m["joint"] for m in t])),
                        "T_unchanged": float(np.mean([m["unchanged"] for m in t])),
                        "T_runs_pass": [m["pass"] for m in t], "T_runs_joint": [m["joint"] for m in t],
                        "lcom4": sum(m["red_sum"] for m in t) / rn if rn else float("nan")})
    return out


# =========================================================================== decision
def selected_path(model: str) -> str:
    return os.path.join(S.mdir(model, ""), "selected.json")


def decide(model: str) -> dict:
    """Apply the seven rules to each group from V outcomes and training losses only."""
    base = base_parts(model)
    bv = float(np.mean([r["test_pass"] for r in base["neutral"][0]]))
    out = {"model": model, "base_V_neutral": bv, "delta": DELTA, "seeds": SEEDS, "groups": {}}
    for g in GROUPS:
        cells = group_cells(model)[g]
        cands = [s for n, sp in cells if (s := summary(model, n, sp, base, False))]
        picks = {r: (p["key"] if (p := RR.FUNCS[r](cands, {"bV": bv})) else None) for r in RULES}
        safe = [c["key"] for c in cands if c["V_neutral"] >= bv - DELTA - 1e-9]
        out["groups"][g] = {"candidates": cands, "picks": picks, "safe_V": safe}
    return out


def load_selected(model: str) -> dict | None:
    p = selected_path(model)
    return S.read_json(p) if os.path.exists(p) else None


def picked_cells(model: str, sel: dict) -> list:
    by = dict(all_cells(model))
    names = sorted({k for g in sel["groups"].values() for k in g["picks"].values() if k})
    return [(n, by[n]) for n in names]


def ksweep_cells(model: str, sel: dict) -> tuple:
    """(V+T cells with 2 and 4 edits, T-only one-edit cells) at the R-proposed three-edit picks."""
    by, vt, t1 = dict(grid_cells(model)), [], []
    for g in KGROUPS:
        k3 = sel["groups"][g]["picks"]["R-proposed"]
        if not k3:
            continue
        sp = by[k3]
        for k in (2, 4):
            vt.append(("k%d.%s" % (k, k3[3:]), k_spec(model, k, sp.objective, sp.lam, sp.lr)))
        one = "e1." + k3[3:]
        t1.append((one, by[one]))
    return vt, t1


# =========================================================================== orchestration
def run_model(model: str, session, budget, phase: str = "core") -> bool:
    if phase == "ksweep":
        sel = load_selected(model)
        if sel is None:
            print("[indep] %s: no decision yet; sweep skipped" % model, flush=True)
            return True
        vt, t1 = ksweep_cells(model, sel)
        return C.execute(C.stage_jobs(model, vt + t1, KSEEDS, "V"), session, budget) and             C.execute(C.stage_jobs(model, vt + t1, KSEEDS, "T"), session, budget)
    if not C.execute(C.base_jobs(model), session, budget):
        return False
    if not C.execute(C.stage_jobs(model, all_cells(model), SEEDS, "V"), session, budget):
        return False
    sel = load_selected(model)
    if sel is None:
        sel = decide(model)
        sel["frozen_sha"] = S.sha(session.frozen) if session.frozen else None
        sel["decided_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        S.write_json(selected_path(model), sel)
        S.ledger({"kind": "indep_selected", "model": model,
                  "picks": {g: v["picks"] for g, v in sel["groups"].items()}})
    return C.execute(C.stage_jobs(model, picked_cells(model, sel), SEEDS, "T"), session, budget)


def run_all(frozen: dict, max_hours: float | None, models, phase: str = "core") -> int:
    session, budget = C.ConfirmSession(frozen), C.Budget(max_hours)
    for m in models:
        if not run_model(m, session, budget, phase):
            return 3
    print("[indep] ALL DONE", flush=True)
    return 0


def dry_run() -> dict:
    out = {}
    for m in MODELS:
        js = C.base_jobs(m) + C.stage_jobs(m, all_cells(m), SEEDS, "V")
        out[m] = {"phase1": C.estimate(js), "cells": len(all_cells(m))}
    return out


def _take_over_stale_lock() -> bool:
    """If the GPU lock was left by an earlier indep process that no longer runs, take it over by
    rewriting its owner file (no deletion); return True. False if there is no such lock."""
    from .gap_rank import LOCK_DIR
    own = os.path.join(LOCK_DIR, "owner.txt")
    if not os.path.exists(own):
        return False
    txt = open(own, encoding="utf-8").read()
    pid = int(txt.split()[1]) if txt.startswith("pid ") else -1
    alive = os.system('tasklist /FI "PID eq %d" | find "%d" >NUL' % (pid, pid)) == 0
    if "actreg_rr indep" not in txt or alive:
        return False
    with open(own, "w", encoding="utf-8") as f:
        f.write("pid %d\npurpose actreg_rr indep\nsince %s\n(taken over from dead pid %d)\n"
                % (os.getpid(), time.strftime("%Y-%m-%d %H:%M:%S"), pid))
    print("[indep] took over the lock left by dead pid %d" % pid, flush=True)
    return True


def _release(lock_dir: str) -> None:
    os.remove(os.path.join(lock_dir, "owner.txt"))
    os.rmdir(lock_dir)


def _commit() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", K.REPO, "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:                                   # noqa: BLE001
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--models", nargs="+", choices=MODELS)
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--phase", choices=("core", "ksweep"), default="core")
    ap.add_argument("--no-lock", action="store_true",
                    help="second lane: runs while another indep lane holds the GPU lock")
    a = ap.parse_args(argv)
    print("[indep] output %s" % K.OUT, flush=True)
    if a.dry_run:
        print(json.dumps(dry_run(), indent=1))
        return
    if a.report:
        from . import indep_report
        indep_report.main()
        return
    if a.run:
        from .gap_rank import gpu_lock
        frozen = D.load_frozen(required=True)
        print("[indep] start %s commit %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), _commit()), flush=True)
        models = tuple(a.models) if a.models else MODELS
        if a.no_lock:
            rc = run_all(frozen, a.max_hours, models, a.phase)
        else:
            from .gap_rank import LOCK_DIR
            if _take_over_stale_lock():
                try:
                    rc = run_all(frozen, a.max_hours, models, a.phase)
                finally:
                    _release(LOCK_DIR)
            else:
                with gpu_lock("actreg_rr indep"):
                    rc = run_all(frozen, a.max_hours, models, a.phase)
        print("=== end %s exit %d" % (time.strftime("%Y-%m-%d %H:%M:%S"), rc), flush=True)
        sys.exit(rc)
    ap.error("nothing to do")


if __name__ == "__main__":
    main()
