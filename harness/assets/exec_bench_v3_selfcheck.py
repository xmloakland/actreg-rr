# -*- coding: utf-8 -*-
"""Frozen self-check gate for exec_bench_v3 (see exec_bench_v3_spec.md section 5).

Validates every task in exec_bench_v3_tasks.json against the four frozen
validity rules BEFORE any model generation (PREREG_CONFIRMATORY.md section 3:
"self-check gate identical"):

  V1 parseable            ast.parse(source) succeeds
  V2 low cohesion         LCOM4(source) >= 2 (repo metric, exclude_init=True,
                          connect_via_self_calls=True)
  V3 oracle floor         the embedded behavior test passes against the ORIGINAL
                          source (exit 0 in an isolated subprocess)
  V4 no structure peek    the test references only the entry class's public
                          method API: no imports, no reflection, no underscore
                          attributes, no non-call attribute access

Run either way:
  python -m pytest exec_bench_v3_selfcheck.py -q     (one pytest case per task)
  python exec_bench_v3_selfcheck.py                  (summary table)

No model is ever run by this script; it exercises reference implementations only.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

try:
    import pytest
except ImportError:  # the gate itself does not need pytest
    pytest = None

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS_JSON = os.path.join(HERE, "exec_bench_v3_tasks.json")
# actreg-rr: the LCOM4 metric is vendored next to this file (see PROVENANCE.json);
# the frozen checks themselves are unchanged.
METRIC_PATH = os.path.join(HERE, "metric_lcom.py")

_spec = importlib.util.spec_from_file_location("metric_lcom", METRIC_PATH)
metric_lcom = importlib.util.module_from_spec(_spec)
sys.modules["metric_lcom"] = metric_lcom
_spec.loader.exec_module(metric_lcom)
LCOM = metric_lcom.LCOM4Metric()  # defaults: exclude_init=True, connect_via_self_calls=True

with open(TASKS_JSON, "r", encoding="utf-8") as _f:
    BENCH = json.load(_f)
TASKS = BENCH["tasks"]

ALLOWED_GLOBALS = {"ValueError", "KeyError", "AssertionError", "True", "False", "None"}
FORBIDDEN_CALLS = {"isinstance", "type", "vars", "dir", "getattr", "hasattr",
                   "setattr", "delattr", "globals", "locals", "eval", "exec",
                   "compile", "__import__"}


def check_v1(task):
    try:
        ast.parse(task["source"])
        return []
    except SyntaxError as e:
        return ["V1: source does not parse: %s" % e]


def check_v2(task):
    lcom4 = int(LCOM.score_full(task["source"]).lcom4)
    if lcom4 < 2:
        return ["V2: LCOM4=%d < 2" % lcom4]
    if lcom4 != task["clusters_lcom4"]:
        return ["V2: recorded clusters_lcom4=%d != measured %d" % (task["clusters_lcom4"], lcom4)]
    return []


def check_v3(task, timeout=30):
    script = task["source"] + "\n\n" + task["test"] + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            tail = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "nonzero exit"
            return ["V3: oracle test fails on original source: %s" % tail]
        return []
    except subprocess.TimeoutExpired:
        return ["V3: oracle test timeout"]
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def check_v4(task):
    problems = []
    entry = task["entry"]
    try:
        tree = ast.parse(task["test"])
    except SyntaxError as e:
        return ["V4: test does not parse: %s" % e]
    assigned = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            problems.append("V4: import statement in test")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
    call_attr_nodes = {id(n.func) for n in ast.walk(tree)
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in assigned and node.id != entry and node.id not in ALLOWED_GLOBALS:
                problems.append("V4: references global %r" % node.id)
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                problems.append("V4: underscore attribute %r" % node.attr)
            elif id(node) not in call_attr_nodes:
                problems.append("V4: non-call attribute access %r (state peek)" % node.attr)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                problems.append("V4: reflection call %r" % node.func.id)
    return problems


def check_all(task):
    return check_v1(task) + check_v2(task) + check_v3(task) + check_v4(task)


def test_task_validity(task):
    problems = check_all(task)
    assert not problems, "; ".join(problems)


if pytest is not None:
    test_task_validity = pytest.mark.parametrize(
        "task", TASKS, ids=[t["name"] for t in TASKS])(test_task_validity)


def test_bench_shape():
    assert BENCH["n_tasks"] == len(TASKS) >= 60
    assert len({t["name"] for t in TASKS}) == len(TASKS)
    assert "Python code" in BENCH["prompts"]["neutral"]          # multi-class-safe rewording
    assert "Python class" not in BENCH["prompts"]["neutral"]     # old destructive wording banned


def main():
    n_ok = 0
    for t in TASKS:
        problems = check_all(t)
        ok = not problems
        n_ok += ok
        print("%-26s %-6s LCOM4=%d  %s%s" % (
            t["name"], t["difficulty"], t["clusters_lcom4"],
            "OK" if ok else "<-- PROBLEM ", "; ".join(problems)))
    print("\n%d/%d tasks pass the frozen validity gate" % (n_ok, len(TASKS)))
    return n_ok == len(TASKS)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
