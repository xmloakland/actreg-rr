"""Code handling shared by training, evaluation and calibration. Torch-free.

Everything here is copied from paper 1's harness so paper 2 scores exactly as paper 1 did:
LCOM4 via the vendored metric (`assets/metric_lcom.py`), `extract_code` from
`p3_exp/common.py`, the behavior-test runner, and the dev-split trace-equivalence check
from `confirmatory/run_confirmatory.py`. Only paths changed.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

from . import config as K

_spec = importlib.util.spec_from_file_location("actreg2_metric_lcom",
                                               os.path.join(K.ASSETS, "metric_lcom.py"))
_metric = importlib.util.module_from_spec(_spec)
sys.modules["actreg2_metric_lcom"] = _metric
_spec.loader.exec_module(_metric)
_LCOM = _metric.LCOM4Metric()


def parses(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except Exception:
        return False


def lcom4(code: str) -> float:
    """LCOM4 of the primary class; 0.0 if unparseable (caller treats as failure)."""
    try:
        return float(_LCOM.score(code))
    except Exception:
        return 0.0


def lcom4_per_class(code: str):
    try:
        tree = ast.parse(code)
    except Exception:
        return []
    return [int(_LCOM._score_class(c).lcom4)
            for c in ast.walk(tree) if isinstance(c, ast.ClassDef)]


def lcom4_mean(code: str) -> float:
    ls = lcom4_per_class(code)
    return float(sum(ls) / len(ls)) if ls else 0.0


# --- extraction (verbatim from p3_exp/common.py) ----------------------------------------
_BLOCK_START = re.compile(r"^(class |def |async def |@|import |from )")


def _toplevel_blocks(src: str) -> str:
    lines = src.splitlines()
    blocks, cur = [], []

    def flush():
        if cur:
            blocks.append("\n".join(cur))
            cur.clear()
    for ln in lines:
        if _BLOCK_START.match(ln):
            flush()
            cur.append(ln)
        elif cur and (ln.strip() == "" or ln[:1] in (" ", "\t")):
            cur.append(ln)
        else:
            flush()
    flush()
    good = [b.rstrip() for b in blocks if parses(b)]
    return "\n\n".join(good)


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if m and parses(m.group(1).strip()):
        return m.group(1).strip()
    blocks = _toplevel_blocks(text)
    if blocks and parses(blocks):
        return blocks
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if _BLOCK_START.match(ln)), 0)
    cand = "\n".join(lines[start:]).strip()
    if parses(cand):
        return cand
    clines = cand.splitlines()
    for end in range(len(clines), 0, -1):
        prefix = "\n".join(clines[:end]).rstrip()
        if prefix and parses(prefix):
            return prefix
    return cand


# --- behavior tests ----------------------------------------------------------------------
def _run_script(script: str, timeout: int) -> subprocess.CompletedProcess | None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        path = f.name
    try:
        return subprocess.run([sys.executable, path], capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def run_behavior_test(generated_code: str, test_src: str, timeout: int = 20) -> dict:
    """Generated code + embedded test in an isolated subprocess. Pass = exit 0."""
    if not parses(generated_code):
        return {"pass": False, "parses": False, "error": "syntax"}
    p = _run_script(generated_code + "\n\n" + test_src + "\n", timeout)
    if p is None:
        return {"pass": False, "parses": True, "error": "timeout"}
    ok = p.returncode == 0
    err = "" if ok else (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "nonzero")
    return {"pass": ok, "parses": True, "error": err}


DEV_HARNESS_BODY = r'''
import inspect, sys

def _methods_of(obj):
    out = []
    for n in dir(obj):
        if n.startswith("_"):
            continue
        try:
            f = getattr(obj, n)
        except Exception:
            continue
        if callable(f):
            out.append(n)
    return sorted(out)

def _trace(code, methods):
    ns = {}
    exec(code, ns)
    obj = ns[NAME]()
    out = []
    for nm in methods:
        f = getattr(obj, nm, None)
        if not callable(f):
            out.append((nm, "MISSING")); continue
        try:
            k = len(inspect.signature(f).parameters)
        except Exception:
            k = 0
        args = [7, 3][:k]
        try:
            out.append((nm, repr(f(*args))))
        except Exception as e:
            out.append((nm, "ERR:" + type(e).__name__))
    return out

ns0 = {}
exec(ORIG, ns0)
if NAME not in ns0:
    sys.exit(2)
METHODS = _methods_of(ns0[NAME]())
try:
    a = _trace(ORIG, METHODS)
    b = _trace(CAND, METHODS)
except Exception:
    sys.exit(3)
sys.exit(0 if a == b else 1)
'''


def dev_behavior_equal(orig: str, cand: str, name: str, timeout: int = 20) -> bool:
    """Public-API trace equivalence, used only on the dev split (paper 1's rule)."""
    script = ("ORIG = " + json.dumps(orig) + "\n" + "CAND = " + json.dumps(cand) + "\n"
              + "NAME = " + json.dumps(name) + "\n" + DEV_HARNESS_BODY)
    p = _run_script(script, timeout)
    return p is not None and p.returncode == 0
