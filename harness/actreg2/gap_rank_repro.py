"""Reproduction gate of the rank study (runs_gap/rank/DESIGN.md, M3): before any study cell, rerun
two of K's rank-8 trainings with their T cells and the base T cells, in runs_gap/rank/repro/, and
compare them with K's stored files. The record `repro/gate.json` is written once (never overwritten);
the runner reads it and shares K's r8 cells only if it passed.

Pass criteria (frozen): per training, order_head identical, loss_trace relative difference <= 1e-4 at
every step, final edit norm within 1%; per T cell, per-task neutral pass (neutral prompt) and directive
joint (directive prompt) identical on >= 35 of 36 tasks; base T cells identical on 36 of 36 (pass and
joint, both prompts). The git diff f0fd789..rank-design-v1 on the code path goes to repro/code_diff.patch.
Fail action (frozen): the study reruns all 7 of K's r8 trainings and their 14 T cells in its own tree
(gap_rank_jobs.SHARE off) and reports K's r8 values beside the contrasts, not in them; a failing base
part also turns off sharing of the base cells.
"""
from __future__ import annotations

import json
import os
import subprocess

from . import config as K
from . import factors_jobs as J
from . import factors_run as FR
from . import gap_rank_jobs as G

REF_COMMIT, TAG = "f0fd789", "rank-design-v1"
LOSS_RTOL, NORM_RTOL, MIN_AGREE, N_T = 1e-4, 0.01, 35, 36
CODE_PATH = tuple("harness/actreg2/%s.py" % m for m in (
    "factors_train", "factors_run", "factors_full", "factors_jobs", "nextexp", "families", "trainer",
    "evaluate", "modeling", "scoring", "codeutil", "bench", "confirm", "run", "config", "store"))
GATE_TRAININGS = (("qwen3b", 1e-4), ("sc2_3b", 3e-4))


def gate_trainings() -> list:
    return [J.FTrain(m, J.FSpec("F2", lr), 700) for m, lr in GATE_TRAININGS]


def gate_jobs() -> list:
    out = []
    for t in gate_trainings():
        out += [J.FEval(t.model, None, pr, "T") for pr in J.PROMPTS]
        out += [t] + [J.FEval(t.model, t, pr, "T") for pr in J.PROMPTS]
    return out


def repro_dirs(out: str) -> tuple:
    return (os.path.join(out, "repro"),
            os.path.join(os.environ.get("ACTREG2_GAP_ADAPTERS") or G.ADAPTER_ROOT, "repro"))


# =========================================================================== comparisons
def _read(p: str) -> dict:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def compare_training(new: dict, ref: dict) -> dict:
    """Sidecar diagnostics of the rerun vs K's."""
    a, b = new["diag"], ref["diag"]
    la, lb = a["loss_trace"], b["loss_trace"]
    rel = [abs(x - y) / max(abs(y), 1e-12) for x, y in zip(la, lb)] if len(la) == len(lb) else [float("inf")]
    na = a["points"][str(a["steps"])]["edit_norm"]
    nb = b["points"][str(b["steps"])]["edit_norm"]
    norm_rel = abs(na - nb) / max(abs(nb), 1e-12)
    out = {"order_head_identical": a["order_head"] == b["order_head"], "loss_max_rel_diff": max(rel),
           "edit_norm": [na, nb], "edit_norm_rel_diff": norm_rel, "n_params": [a["n_params"], b["n_params"]]}
    out["passed"] = bool(out["order_head_identical"] and max(rel) <= LOSS_RTOL and norm_rel <= NORM_RTOL)
    return out


def agree(ra: list, rb: list, field: str) -> int:
    return sum(bool(x[field]) == bool(y[field]) for x, y in zip(ra, rb))


def compare_cell(new: list, ref: list, prompt: str) -> dict:
    field = "test_pass" if prompt == "neutral" else "joint"
    out = {"n": len(new), "pass_agree": agree(new, ref, "test_pass"), "joint_agree": agree(new, ref, "joint"),
           "gen_identical": sum(x.get("gen") == y.get("gen") for x, y in zip(new, ref)),
           "gated_field": field}
    out["passed"] = len(new) == len(ref) == N_T and agree(new, ref, field) >= MIN_AGREE
    return out


def compare_base(new: list, ref_a: list) -> dict:
    ref = ref_a[J.N_VAL:]
    out = {"n": len(new), "pass_agree": agree(new, ref, "test_pass"), "joint_agree": agree(new, ref, "joint"),
           "gen_identical": sum(x.get("gen") == y.get("gen") for x, y in zip(new, ref))}
    out["passed"] = len(new) == len(ref) == N_T and out["pass_agree"] == N_T and out["joint_agree"] == N_T
    return out


def code_diff(path: str) -> dict:
    """git diff REF_COMMIT..TAG on the code path, saved as a patch; its stat in the record."""
    def git(*args):
        return subprocess.run(["git", "-C", K.REPO, *args], capture_output=True, text=True, timeout=60)
    if git("rev-parse", "--verify", "--quiet", TAG + "^{commit}").returncode != 0:
        return {"error": "tag %s not found" % TAG}
    diff = git("diff", REF_COMMIT, TAG, "--", *CODE_PATH).stdout
    stat = git("diff", "--stat", REF_COMMIT, TAG, "--", *CODE_PATH).stdout
    FR.write_new(path, {"ref": REF_COMMIT, "tag": TAG, "files": list(CODE_PATH), "diff": diff})
    return {"ref": REF_COMMIT, "tag": TAG, "stat": stat.strip().splitlines()[-1:] if stat.strip() else [],
            "changed_files": [ln.split("|")[0].strip() for ln in stat.splitlines() if "|" in ln],
            "patch": path}


def evaluate_gate(paths: dict, rdir: str) -> dict:
    """Compare the finished gate jobs (through the routed `paths`) with K's stored files."""
    rec = {"trainings": {}, "cells": {}, "base": {}}
    for t in gate_trainings():
        rec["trainings"][t.key] = compare_training(_read(paths["sidecar"](t)), _read(G.shared_sidecar(t)))
        for pr in J.PROMPTS:
            e = J.FEval(t.model, t, pr, "T")
            rec["cells"][e.key] = compare_cell(_read(paths["cell_path"](e))["recs"],
                                               _read(G.shared_cell(e))["recs"], pr)
            b = J.FEval(t.model, None, pr, "T")
            a = J.FEval(t.model, None, pr, "A")
            rec["base"][b.key] = compare_base(_read(paths["cell_path"](b))["recs"], _read(G.shared_cell(a))["recs"])
    rec["r8_passed"] = all(v["passed"] for v in rec["trainings"].values()) and \
        all(v["passed"] for v in rec["cells"].values())
    rec["base_passed"] = all(v["passed"] for v in rec["base"].values())
    rec["passed"] = rec["r8_passed"] and rec["base_passed"]
    rec["criteria"] = {"loss_rtol": LOSS_RTOL, "edit_norm_rtol": NORM_RTOL, "min_agree": MIN_AGREE,
                       "n_tasks": N_T, "base": "36/36 pass and joint, both prompts"}
    rec["code_diff"] = code_diff(os.path.join(rdir, "code_diff.json"))
    return rec


def ensure_gate(frozen: dict, log, out: str) -> dict:
    """Run the gate once (in repro/, nothing shared) and write repro/gate.json; return the record."""
    from . import gap_rank as GR
    rdir, rad = repro_dirs(out)
    gp = os.path.join(rdir, "gate.json")
    if os.path.exists(gp):
        rec = _read(gp)
        log.line("GATE record exists (%s): passed %s" % (gp, rec["passed"]))
        return rec
    share, share_base = G.SHARE, G.SHARE_BASE
    G.SHARE = G.SHARE_BASE = False
    try:
        with GR.routed(rdir, rad) as P:
            session = FR.FxSession(frozen, log)
            try:
                res = FR.execute(gate_jobs(), session, G.Costs())
            finally:
                session.release()
            if res["remaining"]:
                raise SystemExit("REFUSING: the reproduction gate did not finish (%s)" % res)
            rec = evaluate_gate(P, rdir)
            rec["exec"] = res
            FR.write_new(gp, rec)
    finally:
        G.SHARE, G.SHARE_BASE = share, share_base
    log.line("GATE written %s: passed %s (r8 %s, base %s)" % (gp, rec["passed"], rec["r8_passed"],
                                                               rec["base_passed"]))
    return rec
