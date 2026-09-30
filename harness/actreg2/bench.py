"""The frozen executable bench (exec_bench_v3, 66 tasks) and its gates. Torch-free.

Mirrors paper 1's `confirmatory/bench_v3.py`: tasks and prompts come only from the frozen
JSON, the 67-check self-check must pass in-process before any task is handed out, and the
neutral prompt must be the multi-class-safe wording (PREREG §4). Adds the PREREG §5
oracle floor: a task is excluded only if its ORIGINAL source fails its own behavior test,
decided before any arm generates.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys

from . import codeutil as U
from . import config as K


def _bench() -> dict:
    with open(K.BENCH_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_assets() -> dict:
    """Every vendored asset must match the SHA-256 recorded in PROVENANCE.json."""
    with open(os.path.join(K.ASSETS, "PROVENANCE.json"), "r", encoding="utf-8") as f:
        prov = json.load(f)
    bad = {}
    for rel, meta in prov.items():
        h = hashlib.sha256(open(os.path.join(K.ASSETS, rel), "rb").read()).hexdigest()
        if h != meta["sha256"]:
            bad[rel] = h
    if bad:
        raise SystemExit("REFUSING TO RUN: vendored assets differ from PROVENANCE.json: %s"
                         % sorted(bad))
    return {"n_assets": len(prov), "ok": True}


def run_gate() -> dict:
    spec = importlib.util.spec_from_file_location(
        "actreg2_selfcheck", os.path.join(K.ASSETS, "exec_bench_v3_selfcheck.py"))
    gate = importlib.util.module_from_spec(spec)
    sys.modules["actreg2_selfcheck"] = gate
    spec.loader.exec_module(gate)
    failures = {t["name"]: p for t in gate.TASKS if (p := gate.check_all(t))}
    try:
        gate.test_bench_shape()
        shape_ok = True
    except AssertionError:
        shape_ok = False
    n = len(gate.TASKS)
    return {"passed": not failures and shape_ok, "n_checks": n + 1, "n_tasks": n,
            "n_ok": n - len(failures), "shape_ok": shape_ok, "failures": failures}


def require_gate() -> dict:
    verify_assets()
    res = run_gate()
    if not res["passed"]:
        raise SystemExit("REFUSING TO RUN: exec_bench_v3 self-check failed: %s"
                         % json.dumps(res["failures"])[:2000])
    return res


def load_tasks() -> list:
    b = _bench()
    if b["n_tasks"] != len(b["tasks"]) or len(b["tasks"]) < 60:
        raise SystemExit("bench JSON shape violation")
    return b["tasks"]


def load_prompts() -> dict:
    p = _bench()["prompts"]
    if "Python class" in p["neutral"] or "Python code" not in p["neutral"]:
        raise SystemExit("bench JSON neutral prompt is not the frozen multi-class-safe wording")
    return {"neutral": p["neutral"], "directive": p["directive"]}


def oracle_floor(tasks: list) -> dict:
    """PREREG §5: {task name: passes its own test on the original source}."""
    return {t["name"]: bool(U.run_behavior_test(t["source"], t["test"], timeout=30)["pass"])
            for t in tasks}


def prepared_tasks() -> tuple[list, dict]:
    """Gate, oracle-floor exclusion, and precomputed before-metrics. Returns (tasks, floor)."""
    require_gate()
    tasks = load_tasks()
    floor = oracle_floor(tasks)
    kept = [{**t, "prim_before": U.lcom4(t["source"]), "mean_before": U.lcom4_mean(t["source"])}
            for t in tasks if floor[t["name"]]]
    return kept, floor
