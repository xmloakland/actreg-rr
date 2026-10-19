"""The effectiveness analysis (harness/analysis/effectiveness.py): helpers on hand-made
records, and the real confirmatory cells of one model, read-only."""
import json
import os
import sys

import numpy as np
import pytest
from scipy import stats

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HARNESS, "analysis"))

import effectiveness as E  # noqa: E402

MODEL, COND = "qwen3b", "edit_actreg"


# ------------------------------------------------------------------ helpers on hand-made data
def test_same_as_base_follows_the_paper_convention():
    assert E.same_as_base("class A:\n    pass\n", "  class A:\n    pass")
    assert not E.same_as_base("class A:\n  pass", "class A:\n    pass")       # inner spaces count
    assert E.same_ignoring_ws("class A:\n  pass", "class  A :\n\n    pass")
    assert not E.same_ignoring_ws("class A: pass", "class B: pass")


def test_t_interval_matches_scipy_and_handles_degenerate_input():
    d = [0.1, 0.3, -0.05, 0.2, 0.15]
    r = E.t_interval(d)
    h = stats.t.ppf(0.975, 4) * np.std(d, ddof=1) / np.sqrt(5)
    assert r["n"] == 5 and abs(r["mean"] - np.mean(d)) < 1e-12
    assert abs(r["lo"] - (np.mean(d) - h)) < 1e-12 and abs(r["hi"] - (np.mean(d) + h)) < 1e-12
    assert abs(r["p"] - stats.ttest_1samp(d, 0.0).pvalue) < 1e-12 and r["n_positive"] == 4
    c = E.t_interval([0.25, 0.25, 0.25])          # exact in binary: sd is exactly 0
    assert c["sd"] == 0 and c["lo"] == c["hi"] == 0.25 and c["p"] == 0.0
    z = E.t_interval([0.0, 0.0])
    assert z["p"] == 1.0
    one = E.t_interval([0.4])
    assert one["n"] == 1 and one["mean"] == 0.4 and np.isnan(one["lo"])


def _rec(i, diff, test_pass, red, gen, sim=0.5):
    return {"id": "t%d" % i, "difficulty": diff, "test_pass": test_pass, "mean_red": red,
            "joint": bool(test_pass and red is not None and red > 0), "diff_sim": sim, "gen": gen}


def test_run_metrics_and_aggregate_on_hand_made_records():
    base_dir = [_rec(0, "easy", True, 1.0, "a"), _rec(1, "medium", False, 1.0, "b"),
                _rec(2, "hard", True, 0.0, "c")]
    base_neu = [_rec(0, "easy", True, 0.0, "A"), _rec(1, "medium", True, 0.0, "B"),
                _rec(2, "hard", True, 0.0, "C")]
    base = {"directive": {"recs": base_dir}, "neutral": {"recs": base_neu}}
    run1_dir = [_rec(0, "easy", True, 2.0, "a "), _rec(1, "medium", True, 0.5, "x"),
                _rec(2, "hard", True, 0.0, "c", sim=None)]
    run1_neu = [_rec(0, "easy", True, 0.0, "A\n"), _rec(1, "medium", True, 0.0, "B"),
                _rec(2, "hard", True, 0.0, "zzz")]
    run2_dir = [_rec(0, "easy", False, None, "q"), _rec(1, "medium", True, 1.5, "b"),
                _rec(2, "hard", True, 1.0, "c")]
    run2_neu = [_rec(0, "easy", True, 0.0, "A"), _rec(1, "medium", True, 0.0, "y"),
                _rec(2, "hard", True, 0.0, "C")]
    runs = {7: E.run_metrics(run1_dir, run1_neu, base), 8: E.run_metrics(run2_dir, run2_neu, base)}
    m1 = runs[7]
    assert m1["joint"] == pytest.approx(2 / 3) and m1["pass"] == 1.0
    assert m1["same_neutral"] == pytest.approx(2 / 3) and m1["same_directive"] == pytest.approx(2 / 3)
    assert m1["diff_sim_directive"]["n_missing"] == 1 and m1["passing_mean_red"] == [2.0, 0.5, 0.0]
    agg = E.aggregate(runs, base_dir)
    assert agg["n_runs"] == 2 and agg["seeds"] == [7, 8]
    assert agg["directive_joint"]["mean"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert agg["delta_vs_prompt_runs"]["mean"] == pytest.approx(2 / 3 - 1 / 3)
    assert agg["delta_vs_prompt_tasks"]["mean"] == pytest.approx(2 / 3 - 1 / 3)
    assert agg["delta_vs_prompt_tasks"]["mean_over_tasks_equals_run_mean"]
    red = agg["reduction_on_passing"]
    assert red["n_passing"] == 5 and red["share_gt0"] == pytest.approx(4 / 5)
    assert red["share_ge1"] == pytest.approx(3 / 5) and red["median"] == 1.0
    assert agg["joint_by_difficulty"]["easy"]["mean"] == 0.5
    assert agg["joint_by_difficulty"]["easy"]["base"] == 1.0 and agg["joint_by_difficulty"]["hard"]["n_tasks"] == 1
    assert agg["same_as_base"]["same_neutral"]["mean"] == pytest.approx((2 / 3 + 2 / 3) / 2)
    assert agg["directive_pass"]["mean"] == pytest.approx((1.0 + 2 / 3) / 2)


# ------------------------------------------------------------------ real cells, read-only
@pytest.fixture(scope="module")
def real():
    if not os.path.isdir(os.path.join(E.CONFIRM, MODEL, "cells")):
        pytest.skip("confirmatory cells of %s are not on this machine" % MODEL)
    design = E.load(os.path.join(E.CONFIRM, "CONFIRM_RESULTS.json"))["design"]
    res = E.analyse_tree(E.CONFIRM, MODEL, "test.", design["seeds_test"], design["n_val"], 1)
    return design, res


def test_real_cells_cover_36_tasks_x_20_seeds(real):
    design, res = real
    c = res["conditions"][COND]
    assert res["n_test"] == 36 and c["n_runs"] == 20 and c["seeds"] == list(range(500, 520))
    assert len(c["cells"]["directive"]) == 20 and len(c["cells"]["neutral"]) == 20
    n_recs = 0
    for p in c["cells"]["directive"]:
        with open(os.path.join(E.ROOT, p), encoding="utf-8") as f:
            n_recs += len(json.load(f)["recs"])
    assert n_recs == 36 * 20
    assert c["delta_vs_prompt_tasks"]["n"] == 36 and c["delta_vs_prompt_runs"]["n"] == 20
    for k in ("share_gt0", "share_ge1"):
        assert 0.0 <= c["reduction_on_passing"][k] <= 1.0
    assert 0.0 <= c["same_as_base"]["same_neutral"]["mean"] <= 1.0


def test_real_joint_win_equals_the_cell_summaries(real):
    design, res = real
    c = res["conditions"][COND]
    sums = []
    for p in c["cells"]["directive"]:
        with open(os.path.join(E.ROOT, p), encoding="utf-8") as f:
            d = json.load(f)
        seed = d["meta"]["job"]["arm"].rsplit("__s", 1)[1]
        assert abs(c["per_run_joint"][seed] - d["summary"]["joint"]) < 1e-9
        sums.append(d["summary"]["joint"])
    assert abs(c["directive_joint"]["mean"] - float(np.mean(sums))) < 1e-9
    report = E.load(os.path.join(E.CONFIRM, "CONFIRM_RESULTS.json"))["models"][MODEL]
    assert abs(c["directive_joint"]["mean"] - report["test"][COND]["T_directive_joint"]) < 1e-9
    con = report["contrasts"][COND + "_vs_base"]["T_directive_joint_vs_prompt_only"]
    for k in ("mean", "lo", "hi"):
        assert abs(c["delta_vs_prompt_runs"][k] - con[k]) < 1e-9
    # the two pairings of the same difference have the same mean by construction
    assert c["delta_vs_prompt_tasks"]["mean_over_tasks_equals_run_mean"]
    tex = E.tex_joint(os.path.join(E.GEN, "confirm_test.tex"), "Qwen-3B", E.LABELS[COND])
    if tex is not None:
        assert "%.2f" % c["directive_joint"]["mean"] == "%.2f" % tex
