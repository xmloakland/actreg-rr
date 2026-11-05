"""Regression for K's seed set (runs_factors/DESIGN.md, "Third seed rule"): seed 702 enters a K
estimate only for trainings the K rule commissioned (third_seed/{s4,s5,fullft}_cells.json). The s6
third seed later wrote seed-702 cells for qwen3b F2@L25, the same key as s5.qwen3b.F2@probe; those
must not enter K. Pins the stored runs_factors/k_report.json (K3 qwen3b 0.400 [0.278, 0.501]).
Reads the stored result files (read only); skipped where they are absent. CPU only."""
import json
import os

import pytest

from actreg2 import factors_jobs as J
from actreg2 import factors_report as R
from actreg2 import fx_cells as C
from actreg2 import k_report as K

STORED = os.path.join(R.out_dir(), "k_report.json")
pytestmark = pytest.mark.skipif(not os.path.isfile(STORED), reason="stored k_report.json absent")


@pytest.fixture(scope="module")
def stored():
    with open(STORED, encoding="utf-8") as f:
        return json.load(f)


def _cell(name):
    return next(c for st in K.RULE_STUDIES for c in J.cells(st) if c.name == name)


def test_seeds_of_tuple_or_policy():
    c = _cell("s5.qwen3b.ref.lr0.0001")
    assert C.seeds_of(c, (700, 701)) == (700, 701)
    assert C.seeds_of(c, lambda x: (700,) if x is c else ()) == (700,)


def test_s6_cells_sharing_s5_probe_key_do_not_enter_k():
    for lr in ("0.0003", "0.001"):
        c = _cell("s5.qwen3b.F2@probe.lr%s" % lr)
        assert 702 in C.seeds_present(c, (702,))           # the s6 cell exists on disk ...
        assert K.k_seeds(c) == (700, 701)                  # ... but the K rule did not fire here


def test_rule_cells_and_cells_sharing_their_training_keep_702():
    assert K.k_seeds(_cell("s5.qwen3b.ref.lr0.0001")) == (700, 701, 702)
    assert K.k_seeds(_cell("s5.qwen3b.F2@all.lr0.001")) == (700, 701, 702)   # = s4.qwen3b.F2.lr0.001


def test_secondary_seed_sets_match_stored(stored):
    for st in K.RULE_STUDIES:
        for c in J.cells(st):
            assert C.seeds_present(c, K.SEEDS) == stored["secondary"][c.name]["seeds"], c.name


def test_k3_reproduces_stored(stored):
    got = K.k3_model("qwen3b")
    want = stored["k3"]["per_model"]["qwen3b"]
    assert got["difference"]["value"] == pytest.approx(0.4000038300130769, abs=1e-12)
    for k in ("eta2_lr_within_level", "eta2_level", "n_cells", "n_levels", "held"):
        assert got[k] == pytest.approx(want[k], abs=1e-12), k
    for k in ("value", "lo", "hi"):
        assert got["difference"][k] == pytest.approx(want["difference"][k], abs=1e-12), k


def test_k4_k7_and_secondary_of_the_probe_level_match_stored(stored):
    k4 = K.k4()["per_level"]["s5.qwen3b.F2@probe"]
    w4 = stored["k4"]["per_level"]["s5.qwen3b.F2@probe"]
    assert k4["best_t_neutral_pass"] == pytest.approx(w4["best_t_neutral_pass"], abs=1e-12)
    assert k4["best_minus_chosen"] == pytest.approx(w4["best_minus_chosen"], abs=1e-12)
    assert K.k7()["per_model"]["qwen3b"]["probe"]["T_directive_joint"] == pytest.approx(
        stored["k7"]["per_model"]["qwen3b"]["probe"]["T_directive_joint"], abs=1e-12)
    for lr in ("0.0003", "0.001"):
        name = "s5.qwen3b.F2@probe.lr%s" % lr
        got, want = C.secondary(_cell(name), K.SEEDS), stored["secondary"][name]
        assert got == pytest.approx(want, abs=1e-12), name
