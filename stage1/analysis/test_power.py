import os
import numpy as np
import pandas as pd
import pytest

import power as P

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "p1_cells.csv")


@pytest.fixture(scope="module")
def df():
    return P.load(DATA)


def test_reproduces_paper1_neutral_pass(df):
    # Paper 1, Table 1 neutral column: ActReg / sham / task-only pass .73 / .47 / .23
    cm = P.cell_means(df[(df.source == "repro8") & (df.prompt == "neutral")], "pass")
    m = cm.groupby("arm")["value"].mean()
    assert m["actreg"] == pytest.approx(0.729, abs=0.002)
    assert m["sham"] == pytest.approx(0.467, abs=0.002)
    assert m["task_only"] == pytest.approx(0.229, abs=0.002)


def test_reproduces_paper1_anchor_and_h4(df):
    # Paper 1: anchor +0.50 over task-only (8/8 seeds); ActReg vs prompt-only +0.117, 7/8
    a = P.seed_diffs(df, "repro8", "qwen3b", "actreg", "task_only", "neutral", "pass")
    assert len(a) == 8 and a.mean() == pytest.approx(0.50, abs=0.005) and (a > 0).all()
    h4 = P.seed_diffs(df, "repro8", "qwen3b", "actreg", "base", "directive", "joint")
    assert h4.mean() == pytest.approx(0.117, abs=0.002) and (h4 > 0).sum() == 7


def test_seedless_comparator_resolves_per_source(df):
    d = P.seed_diffs(df, "confirm3", "granite3b", "actreg", "base", "directive", "joint")
    assert len(d) == 3


def test_power_matches_simulation():
    for delta, sd, n in [(0.1, 0.1, 8), (0.15, 0.2, 12), (0.05, 0.1, 20)]:
        assert P.power_paired(delta, sd, n) == pytest.approx(
            P.simulate_power(delta, sd, n), abs=0.03)


def test_n_required_monotone():
    n1, n2 = P.n_required(0.2, 0.1), P.n_required(0.1, 0.1)
    assert n1 < n2 and P.power_paired(0.1, 0.1, n2) >= 0.9 > P.power_paired(0.1, 0.1, n2 - 1)


def test_sd_upper_exceeds_estimate():
    assert P.sd_upper(0.1, 3) > P.sd_upper(0.1, 8) > 0.1


def test_power_has_no_nan_far_in_tail():
    # nct.cdf returns nan here in scipy; power must still be ~1
    assert P.power_paired(0.1, 0.032074795, 8, alpha=0.0125) > 0.999
    assert P.power_paired(-0.1, 0.05, 8, sided=1) < 0.01


def test_preserve_flags_qwen_repro(df):
    # base neutral pass 0.767; at margin 0.20 ActReg keeps 7/8 runs, task-only 1/8
    a = P.preserve_flags(df, "repro8", "qwen3b", "actreg", 0.20)
    t = P.preserve_flags(df, "repro8", "qwen3b", "task_only", 0.20)
    assert (a.sum(), t.sum(), len(a)) == (7, 1, 8)


def test_fisher_n_required_orders_by_gap():
    assert P.fisher_n_required(0.9, 0.2, alpha=0.0125) < P.fisher_n_required(0.7, 0.3,
                                                                             alpha=0.0125)


def test_sweep_did_matches_paper1_results():
    # gate_sweep/RESULTS.md s4.4: DiD +0.453, 8/10 runs; A3-A4 at 0.19 +0.647, 10/10
    sw = P.load_sweep(os.path.join(os.path.dirname(DATA), "gate_sweep_runs.csv"))
    d = P.did_runs(sw, "qwen3b")
    assert len(d) == 10 and d.mean() == pytest.approx(0.453, abs=0.002) and (d > 0).sum() == 8
    a = P.sweep_runs(sw, "qwen3b", "actreg", "0.19") - P.sweep_runs(sw, "qwen3b",
                                                                     "task_only", "0.19")
    assert a.mean() == pytest.approx(0.647, abs=0.002) and (a > 0).all()
