"""Gap study G3 (Paper K): LoRA rank at the selected learning rate (runs_gap/rank/DESIGN.md, tag
rank-design-v1).

    python -m actreg2.gap_rank --dry-run                    # cells new vs shared, GPU-hours (CPU)
    python -m actreg2.gap_rank --run --max-hours 3          # gate, then the study (GPU, resumable)
    python -m actreg2.gap_rank --status
    python -m actreg2.gap_rank --run --rerun-r8              # completion addendum (ADDENDUM_completion.md)

Cells, keys, the plan and costs: `actreg2.gap_rank_jobs`; the reproduction gate:
`actreg2.gap_rank_repro`. Training, evaluation and the resumable executor are the factor studies'
(`factors_run.FxSession`, `factors_run.execute`), used through `routed()`, which points their path
functions at this study's trees for the duration of a run:

  results (small)  runs_gap/rank/<model>/cells/<eval key>.json, <model>/sidecars/<train key>.json,
                   ledger.jsonl, logs/gap_rank_<time>.log, repro/ (the gate)   (ACTREG2_OUT)
  adapters         <root>\\actreg_gap\\rank\\<model>\\<train key>.pt               (ACTREG2_GAP_ADAPTERS)
  shared (read)    runs_factors/<model>/{adapters,cells}: K's rank-8 trainings and T cells and the
                   base cells, while the gate passes (gap_rank_jobs.SHARE). Jobs found there are
                   never rerun; every write into runs_factors (or an earlier run tree) is refused.

`--run` first waits while runs_gap/classeval/RUN_PENDING exists (G1 has priority), then holds
<root>\\gpu_lock (mkdir is atomic; owner.txt names the PID and purpose; released by removing owner.txt,
then the directory), retrying every --lock-wait seconds. Inside the lock: the reproduction gate
(once; its record repro/gate.json), then the study under what is left of --max-hours. The log has
the command, commit, environment, one line per finished unit, END with the exit code (0 all
done, 3 stopped with work remaining).

`--rerun-r8` (runs_gap/rank/ADDENDUM_completion.md, tag rank-completion-v1) applies the gate's fail
action literally: K's r8 trainings and T cells are not shared whatever the gate record says, so the
7 shared r8 trainings and their 14 T cells are trained and evaluated in this study's trees (same keys).
Without it the runner behaves as at rank-design-v1.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

from . import config as K
from . import design as D
from . import factors_jobs as J
from . import factors_run as FR
from . import gap_rank_jobs as G

LOCK_DIR = os.environ.get("ACTREG2_GPU_LOCK", r"<root>\gpu_lock")
PENDING = os.environ.get("ACTREG2_DEFER_TO", os.path.join(K.REPO, "runs_gap", "classeval", "RUN_PENDING"))


# =========================================================================== output
def resolve_out(path: str | None = None) -> str:
    """ACTREG2_OUT (or `path`), else runs_gap/rank; refuses every earlier run tree."""
    out = os.path.abspath(path or os.environ.get("ACTREG2_OUT") or G.GAP_OUT)
    norm = os.path.normcase(out)
    for name in G.FORBIDDEN:
        bad = os.path.normcase(os.path.abspath(os.path.join(K.REPO, name)))
        if norm == bad or norm.startswith(bad + os.sep):
            raise SystemExit("REFUSING: %s is inside the earlier run tree %s" % (out, name))
    if os.path.basename(os.path.normpath(out)).lower() in G.FORBIDDEN:
        raise SystemExit("REFUSING: %s is named like an earlier run tree" % out)
    K.OUT = out
    return out


def _guard(path: str) -> None:
    """Refuse a write into runs_factors or any earlier run tree (shared cells are read only)."""
    p = os.path.normcase(os.path.abspath(path))
    roots = [os.path.join(K.REPO, n) for n in G.FORBIDDEN] + [G.SHARED_OUT]
    for root in roots:
        if p.startswith(os.path.normcase(os.path.abspath(root)) + os.sep):
            raise SystemExit("REFUSING to write %s: %s is read only for the rank study" % (path, root))


def _mk(*parts) -> str:
    d = os.path.join(*parts)
    os.makedirs(d, exist_ok=True)
    return d


# =========================================================================== routing
def make_paths(out: str, adapters: str) -> dict:
    """The path functions of factors_run, routed: shared trainings and cells are read from
    runs_factors (while G.SHARE), everything new is written under `out` and `adapters`."""
    orig_write = FR.write_new

    def adapter_path(t, at=None):
        if at is not None:
            raise ValueError("the rank study takes no snapshots")
        if G.train_is_shared(t):
            return G.shared_adapter(t)
        return os.path.join(_mk(adapters, t.model), t.key + ".pt")

    def sidecar(t):
        if G.train_is_shared(t):
            return G.shared_sidecar(t)
        return os.path.join(_mk(out, t.model, "sidecars"), t.key + ".json")

    def cell_path(e):
        return os.path.join(_mk(out, e.model, "cells"), e.key + ".json")

    def excluded_path(t):
        return os.path.join(_mk(out, t.model, "excluded"), t.key + ".json")

    def done(job):
        if isinstance(job, J.FTrain):
            return os.path.exists(sidecar(job)) and os.path.exists(adapter_path(job))
        return os.path.exists(cell_path(job)) or G.eval_is_shared(job)

    def is_excluded(job):
        t = job if isinstance(job, J.FTrain) else job.train
        if t is None:
            return False
        shared = os.path.join(G.SHARED_OUT, t.model, "excluded", t.key + ".json")
        return os.path.exists(excluded_path(t)) or (G.SHARE and os.path.exists(shared))

    def write_new(path, obj):
        _guard(path)
        return orig_write(path, obj)
    return {"adapter_path": adapter_path, "sidecar": sidecar, "cell_path": cell_path,
            "excluded_path": excluded_path, "done": done, "is_excluded": is_excluded,
            "write_new": write_new}


@contextlib.contextmanager
def routed(out: str, adapters: str | None = None):
    """Point factors_run's path functions (and the adapter writer) at this study's trees;
    restore them on exit."""
    from . import factors_train as FT
    adapters = adapters or os.environ.get("ACTREG2_GAP_ADAPTERS") or G.ADAPTER_ROOT
    new = make_paths(out, adapters)
    saved = {k: getattr(FR, k) for k in new}
    save_adapter = FT.save_adapter

    def guarded_save(iv, path, meta):
        _guard(path)
        return save_adapter(iv, path, meta)
    old_out = K.OUT
    try:
        K.OUT = out
        for k, v in new.items():
            setattr(FR, k, v)
        FT.save_adapter = guarded_save
        yield new
    finally:
        for k, v in saved.items():
            setattr(FR, k, v)
        FT.save_adapter = save_adapter
        K.OUT = old_out


# =========================================================================== GPU lock
def _owner(d: str) -> str:
    with contextlib.suppress(OSError):
        with open(os.path.join(d, "owner.txt"), encoding="utf-8") as f:
            return f.read().strip().replace("\n", " | ")
    return "?"


@contextlib.contextmanager
def gpu_lock(purpose: str, wait_sec: float = 180.0, log=None, lock_dir: str | None = None,
             defer_to: str | None = None):
    """Hold the shared GPU lock: wait while `defer_to` exists (a higher-priority job is queued),
    then mkdir (atomic) and owner.txt with PID and purpose; if `defer_to` appeared meanwhile,
    release and wait again. Release: remove owner.txt, then the directory."""
    d, say = lock_dir or LOCK_DIR, (log.line if log else print)
    while True:
        if defer_to and os.path.exists(defer_to):
            say("deferring: %s exists (higher-priority job queued); retry in %.0f s" % (defer_to, wait_sec))
            time.sleep(wait_sec)
            continue
        try:
            os.mkdir(d)
        except FileExistsError:
            say("GPU lock held (%s); retry in %.0f s" % (_owner(d), wait_sec))
            time.sleep(wait_sec)
            continue
        if defer_to and os.path.exists(defer_to):
            os.rmdir(d)
            continue
        break
    try:
        with open(os.path.join(d, "owner.txt"), "w", encoding="utf-8") as f:
            f.write("pid %d\npurpose %s\nsince %s\n" % (os.getpid(), purpose,
                                                       time.strftime("%Y-%m-%d %H:%M:%S")))
        yield d
    finally:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(d, "owner.txt"))
        with contextlib.suppress(OSError):
            os.rmdir(d)


# =========================================================================== log
class Log(FR.Log):
    """factors_run.Log with this study's file name and command line."""

    def __init__(self, out: str, argv: list):
        d = _mk(out, "logs")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path, i = os.path.join(d, "gap_rank_%s.log" % stamp), 1
        while os.path.exists(path):
            path, i = os.path.join(d, "gap_rank_%s_%d.log" % (stamp, i)), i + 1
        self.path = path
        self.line("START command: %s" % " ".join([sys.executable, "-m", "actreg2.gap_rank"] + argv))
        self.line("commit: %s" % FR.git_state())
        self.line("env: %s" % json.dumps(FR.env_info()))
        self.line("output: %s adapters: %s shared (read only): %s"
                  % (out, os.environ.get("ACTREG2_GAP_ADAPTERS") or G.ADAPTER_ROOT, G.SHARED_OUT))


# =========================================================================== dry run, status
def summary(seeds, out: str) -> dict:
    js = G.jobs(seeds)
    shared, new = G.split_shared(js)
    costs = G.Costs()
    with routed(out):
        left = FR.pending(new)
    by_cell = {}
    for c in G.cells():
        ts = [J.FTrain(c.model, c.spec, sd) for sd in c.seeds if sd in seeds]
        by_cell[c.name] = {"seeds": [t.seed for t in ts],
                           "shared_seeds": [t.seed for t in ts if G.train_is_shared(t)]}
    from . import gap_rank_repro as GP
    return {"output": out, "seeds": list(seeds), "cells": len(G.cells()), "jobs": len(js),
            "shared": {"trainings": sum(isinstance(j, J.FTrain) for j in shared),
                       "evals": sum(isinstance(j, J.FEval) for j in shared)},
            "new": costs.estimate(new), "remaining": costs.estimate(left),
            "gate": costs.estimate(GP.gate_jobs()), "cost_source": costs.source, "by_cell": by_cell}


# =========================================================================== run
def _names(path: str | None):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return set(json.load(f))


def run(seeds, frozen: dict, log, out: str, max_hours=None, names=None, rerun_r8: bool = False) -> dict:
    """The reproduction gate (once), then the study jobs under the remaining budget. `rerun_r8`:
    K's r8 cells are never shared (the fail action applied in full; completion addendum)."""
    from . import gap_rank_repro as GP
    t0 = time.time()
    gate = GP.ensure_gate(frozen, log, out)
    G.SHARE, G.SHARE_BASE = bool(gate["r8_passed"]) and not rerun_r8, bool(gate["base_passed"])
    log.line("GATE %s; K's r8 cells %s; K's base cells %s"
             % ("passed" if gate["passed"] else "FAILED",
                "shared" if G.SHARE else ("rerun in this tree (fail action applied in full, --rerun-r8)"
                                          if rerun_r8 else "rerun in this tree (fail action)"),
                "shared" if G.SHARE_BASE else "rerun in this tree (fail action)"))
    left = None if max_hours is None else max_hours - (time.time() - t0) / 3600
    js = G.jobs(seeds, names=names)
    shared, new = G.split_shared(js)
    costs = G.Costs()
    with routed(out):
        est = costs.estimate(FR.pending(new))
        log.line("rank study seeds %s: %d jobs, %d shared (read from runs_factors), %d to run "
                 "(%d train, %d eval), about %.1f GPU-h, budget left %s h"
                 % (list(seeds), len(js), len(shared), est["train"] + est["eval"], est["train"],
                    est["eval"], est["gpu_hours"], "none" if left is None else "%.2f" % left))
        session = FR.FxSession(frozen, log)
        try:
            res = FR.execute(new, session, costs, left)
        finally:
            session.release()
    res.update(shared=len(shared), gate_passed=gate["passed"],
               hours_total=round((time.time() - t0) / 3600, 2))
    return res


# =========================================================================== CLI
def _parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", help="subset of 700,701,702 (default: every seed of the plan)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--cells-from", help="JSON list of cell names to run")
    ap.add_argument("--no-lock", action="store_true", help="CPU tests only: skip the GPU lock")
    ap.add_argument("--lock-wait", type=float, default=180.0)
    ap.add_argument("--rerun-r8", action="store_true",
                    help="never share K's r8 cells: rerun them in this tree (ADDENDUM_completion.md)")
    return ap, ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap, a = _parse(argv)
    out = resolve_out()
    seeds = J.parse_seeds(a.seeds) if a.seeds else G.SEEDS_ALL
    if a.dry_run or a.status:
        if a.rerun_r8:
            G.SHARE = False
        res = summary(seeds, out)
        if a.status:
            res = {k: res[k] for k in ("seeds", "jobs", "shared", "new", "remaining")}
        print(json.dumps(res, indent=1))
        return res
    if not a.run:
        ap.error("give --run, --dry-run or --status")
    frozen = D.load_frozen(required=True)
    log = Log(out, argv)
    code, extra, res = 1, "", None
    try:
        lock = (contextlib.nullcontext() if a.no_lock else
                gpu_lock("actreg_rr gap_rank G3 LoRA rank study (%s)"
                         % ("completion, tag rank-completion-v1" if a.rerun_r8 or a.cells_from else "tag rank-design-v1"), a.lock_wait,
                         log, defer_to=PENDING))
        with lock:
            log.line("GPU lock %s" % ("skipped (--no-lock)" if a.no_lock else "acquired: " + LOCK_DIR))
            res = run(seeds, frozen, log, out, a.max_hours, _names(a.cells_from), a.rerun_r8)
        code = 3 if res["remaining"] else 0
        extra = json.dumps(res)[:2000]
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        extra = str(e)[:500]
        raise
    except BaseException as e:
        code, extra = 1, repr(e)[:500]
        raise
    finally:
        log.end(code, extra)
    if code:
        sys.exit(code)
    return res


if __name__ == "__main__":
    main()
