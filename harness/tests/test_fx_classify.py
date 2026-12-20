"""The vendored classifiers (actreg2.fx_classify) give the same copy-excluded and strict refactor
values as the classifier code the factor reports imported at run time, on stored records of
runs_factors. Skipped when that code (ACTREG3_SRC, default <root>\\actreg3\\src) or the stored
records are absent. CPU only; reads files, writes nothing."""
import glob
import json
import os
import random
import sys
import warnings

import pytest

from actreg2 import fx_cells as C
from actreg2 import fx_classify as FC

REF_SRC = os.environ.get("ACTREG3_SRC", r"<root>\actreg3\src")
RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "runs_factors")
N_MIN = 200


def _reference():
    if not os.path.isdir(os.path.join(REF_SRC, "actreg3")):
        pytest.skip("reference classifier code not present at %s" % REF_SRC)
    if REF_SRC not in sys.path:
        sys.path.append(REF_SRC)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from actreg3 import alias, failacct_ast  # noqa: F401
    return alias, failacct_ast


def _sample(n_cells: int = 40, seed: int = 20261103) -> list:
    files = sorted(glob.glob(os.path.join(RUNS, "*", "cells", "*.json")))
    if not files:
        pytest.skip("no stored records under %s" % RUNS)
    rng = random.Random(seed)
    recs = []
    for f in rng.sample(files, min(n_cells, len(files))):
        with open(f, encoding="utf-8") as fh:
            recs += json.load(fh)["recs"]
    return recs


def _ref_values(alias, fa, r):
    src = fa.sources().get(r["id"])
    exact = alias.is_exact(r, src)
    strict_copy = (not exact) and alias.copy_flags(r.get("gen") or "", src)[0]
    copyex = not exact and not strict_copy and r.get("mean_red") is not None and r["mean_red"] > 0
    strict = False
    if r.get("prim_red") is not None and r["prim_red"] > 0:
        acc = fa.account(r["id"], r.get("gen"), bool(r.get("parses")), r.get("test_err"))
        strict = acc.cause != "no_code" and acc.breaks.n == 0
    return float(copyex), float(strict)


def test_vendored_classifiers_match_reference_on_stored_records():
    alias, fa = _reference()
    recs = _sample()
    assert len(recs) >= N_MIN
    assert FC.sources() == fa.sources()
    diff = []
    for r in recs:
        mine = (C.indicator(r, "copyex"), C.indicator(r, "strict"))
        if mine != _ref_values(alias, fa, r):
            diff.append(r["id"])
    assert not diff, "%d of %d records differ: %s" % (len(diff), len(recs), diff[:5])
    # the sample exercises both outcomes
    assert any(C.indicator(r, "copyex") for r in recs) and any(C.indicator(r, "strict") for r in recs)
    assert not all(C.indicator(r, "copyex") for r in recs)


def test_strict_refactor_requires_code_and_intact_interface():
    src = FC.sources()
    tid = sorted(src)[0]
    base = {"id": tid, "prim_red": 1.0, "parses": True, "test_err": ""}
    assert FC.strict_refactor(dict(base, gen=src[tid]))                       # the original is intact
    assert not FC.strict_refactor(dict(base, gen=""))                         # no code
    assert not FC.strict_refactor(dict(base, gen="x = 1\n"))                  # no class
    assert not FC.strict_refactor(dict(base, gen=src[tid], prim_red=0.0))     # no cohesion gain


def test_copy_excluded_refactor_excludes_copies():
    src = FC.sources()
    tid = sorted(src)[0]
    rec = {"id": tid, "gen": src[tid], "mean_red": 1.0}
    assert not FC.copy_excluded_refactor(rec, src[tid])                       # exact copy
    assert FC.copy_excluded_refactor(dict(rec, gen="class Z:\n    pass\n"), src[tid])
    assert not FC.copy_excluded_refactor(dict(rec, gen="class Z:\n    pass\n", mean_red=0.0), src[tid])
