"""CPU tests for the pure parts of the factors reports: fx_stats (bootstrap, hierarchical bootstrap,
Spearman rows, nested eta-squared, k*), the K rule helpers and the S6 verdict rules, on tiny
synthetic inputs. No result files are read."""
import math

import numpy as np
import pytest

from actreg2 import fx_cells as C
from actreg2 import fx_stats as S
from actreg2 import k_report as K
from actreg2 import s6_report as S6


# ----------------------------------------------------------------------------- fx_stats
def test_task_weights_resample_counts():
    w = S.task_weights(5, 200, np.random.RandomState(0))
    assert w.shape == (200, 5) and np.all(w.sum(1) == 5) and w.min() >= 0


def test_boot_point_interval_and_determinism():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 1.0])
    r = S.boot({"a": a}, lambda d: d["a"], b=2000, seed=1)
    assert r["value"] == pytest.approx(a.mean())
    assert r["lo"] < r["value"] < r["hi"]
    assert S.boot({"a": a}, lambda d: d["a"], b=2000, seed=1) == r
    same = S.boot({"a": a, "b": a.copy()}, lambda d: d["a"] - d["b"], b=500)
    assert same["value"] == 0 and same["lo"] == 0 and same["hi"] == 0      # paired: identical columns
    const = S.boot({"a": np.ones(6)}, lambda d: d["a"], b=500)
    assert const["lo"] == const["hi"] == 1.0


def test_interval_ignores_non_finite():
    assert S.interval(np.array([np.nan, np.inf, 1.0, 2.0, 3.0]), 0.0) == (2.0, 2.0)
    assert all(math.isnan(x) for x in S.interval(np.array([np.nan])))


def test_spearman_rows_signs_and_flat_row():
    y = np.array([[1, 2, 3, 4], [4, 3, 2, 1], [2, 2, 2, 2.0]])
    r = S.spearman_rows([1, 2, 3, 4], y)
    assert r[0] == pytest.approx(1) and r[1] == pytest.approx(-1) and math.isnan(r[2])


def test_eta_nested_between_and_within():
    w, b = S.eta_nested(np.array([1, 1, 5, 5.0]), ["a", "a", "b", "b"])
    assert b[0] == pytest.approx(1) and w[0] == pytest.approx(0)
    w, b = S.eta_nested(np.array([0, 4, 0, 4.0]), ["a", "a", "b", "b"])
    assert b[0] == pytest.approx(0) and w[0] == pytest.approx(1)


def test_kstar_tail_rule():
    ks = (0, 1, 3, 5)
    assert S.kstar(ks, [[0.0, 0.45, 0.5, 0.52]], [0.5])[0] == 1
    assert S.kstar(ks, [[0.0, 0.5, 0.2, 0.5]], [0.5])[0] == 5          # a later k leaves the band
    assert np.isinf(S.kstar(ks, [[0.0, 0.0, 0.0, 0.2]], [0.5])[0])      # only all
    assert S.kstar(ks, [[0.5, 0.5, 0.5, 0.5]], [0.5])[0] == 0
    assert S.kstar(ks, [[0.0, 0.4, 0.4, 0.4]], [0.5])[0] == 1          # exactly 0.10 is within


def test_hier_arm_identity_equals_point_and_handles_missing_seed():
    x = np.array([[[1, 0, 1, 0], [1, 1, 1, 1.0]], [[0, 0, 0, 0], [0, 0, 1, 1.0]]])   # (D=2, S=2, n=4)
    w = np.ones((1, 4))
    sidx = np.array([[0, 1]])
    assert S.hier_arm(x, w, sidx, np.array([[0, 1]]))[0] == pytest.approx(S.point_arm(x))
    assert S.hier_arm(x, w, sidx, np.array([[1, 1]]))[0] == pytest.approx(0.25)
    assert S.hier_arm(x[0], w, np.array([[1, 1]]))[0] == pytest.approx(1.0)       # seed 1 twice
    y = x.copy()
    y[0, 1] = np.nan                                                             # draw 0 lacks seed 1
    assert S.hier_arm(y, w, sidx, np.array([[0, 0]]))[0] == pytest.approx(0.5)
    assert S.point_arm(y) == pytest.approx((0.5 + 0.25) / 2)


def test_three_way():
    assert S.three_way(0.01, 0.2) == "held"
    assert S.three_way(-0.2, -0.01) == "not held"
    assert S.three_way(-0.1, 0.1) == "not resolved"


# ----------------------------------------------------------------------------- K rule helpers
def test_peak_interior_ties_with_end_fail():
    assert K.peak_interior([0.1, 0.5, 0.2])[0]
    assert not K.peak_interior([0.5, 0.2, 0.5])[0]
    assert not K.peak_interior([0.1, 0.5, 0.5])[0]
    assert list(K.peak_interior([[0.1, 0.5, 0.2], [0.9, 0.5, 0.2]])) == [True, False]


def test_lowest_meeting_and_needs_higher():
    lrs = (1e-4, 3e-4, 1e-3)
    assert K.lowest_meeting(lrs, [0.1, 0.4, 0.5], 0.4) == 3e-4
    assert K.lowest_meeting(lrs, [0.1, 0.2, 0.3], 0.4) is None
    assert K.needs_higher(None, 1e-4) and K.needs_higher(None, None)
    assert K.needs_higher(1e-3, 3e-4) and not K.needs_higher(3e-4, 3e-4)
    assert not K.needs_higher(3e-4, None)       # one-layer moves inside the grid, all-layer never does


def test_range_ratio():
    d = {"a": np.array([0.1]), "b": np.array([0.2]), "c": np.array([0.0]), "e": np.array([0.4])}
    assert K.range_ratio(d, ["a", "b"], ["c", "e"])[0] == pytest.approx(0.25)
    z = {"a": np.array([0.1]), "b": np.array([0.1]), "c": np.array([0.3]), "e": np.array([0.3])}
    assert math.isnan(K.range_ratio(z, ["a", "b"], ["c", "e"])[0])


def test_base_indicators_partition_the_2x2():
    recs = [{"test_pass": True, "joint": True, "mean_red": 1.0}, {"test_pass": True, "joint": False, "mean_red": 0.0},
            {"test_pass": False, "joint": False, "mean_red": 2.0}, {"test_pass": False, "joint": False, "mean_red": None}]
    cells = ("joint", "pass_norefac", "fail_refac", "fail_norefac")
    m = np.array([[C.indicator(r, f) for f in cells] for r in recs])
    assert np.all(m.sum(1) == 1) and np.all(np.diag(m) == 1)      # unscoreable -> fail & no-refactor
    with pytest.raises(ValueError):
        C.indicator(recs[0], "nope")


# ----------------------------------------------------------------------------- S6 verdict rules
def _summ(v, lo=None, hi=None, lo90=None, hi90=None):
    return {"value": v, "lo": v if lo is None else lo, "hi": v if hi is None else hi,
            "lo90": v if lo90 is None else lo90, "hi90": v if hi90 is None else hi90}


def _model(all_top1, all_rand1, gap10, kstar, npass):
    return {"all_minus_top1": _summ(all_top1), "all_minus_random1": _summ(all_rand1),
            "gap": {10: _summ(0.0, lo90=gap10[0], hi90=gap10[1])}, "kstar_top": {"value": kstar},
            "curves": {"neutral_pass": npass}}


def test_s6_predictions_rules():
    ok_pass = {"base": 0.8, "top1": 0.75, "random1": 0.7, "random1_draws": [0.6, 0.8, 0.7], "all": 0.71}
    bad_pass = {**ok_pass, "top3": 0.69}
    sel = {"per_model": {"a": _model(0.10, 0.2, (-0.1, 0.14), 5, ok_pass),
                         "b": _model(0.3, 0.12, (-0.14, 0.1), 10, ok_pass)},
           "pooled_gap_1_3": _summ(0.05, -0.01, 0.1)}
    p = S6.predictions(sel)
    assert p["S6-1"]["verdict"] == "held" and p["S6-3"]["verdict"] == "held"
    assert p["S6-4"]["verdict"] == "held" and p["S6-5"]["verdict"] == "held"
    assert p["S6-2"]["verdict"] == "not resolved"
    sel["per_model"]["b"] = _model(0.3, 0.09, (-0.2, 0.1), None, bad_pass)        # k* = all
    sel["pooled_gap_1_3"] = _summ(0.1, 0.02, 0.2)
    p = S6.predictions(sel)
    assert p["S6-1"]["verdict"] == "not held" and p["S6-3"]["verdict"] == "not resolved"
    assert p["S6-4"]["verdict"] == "not held" and p["S6-2"]["verdict"] == "held"
    assert p["S6-5"]["per_model"]["b"]["violations"] == {"top3": 0.69}
    assert p["S6-5"]["per_model"]["a"]["draw_violations"] == {"random1_draws": [0.6, 0.8, 0.7]}


def test_s6_derived_gap_and_kstar_from_accessor():
    vals = {"base": 0.2, "top1": 0.5, "random1": 0.3, "top3": 0.55, "random3": 0.5, "top5": 0.6, "random5": 0.6,
            "top10": 0.6, "random10": 0.6, "top15": 0.6, "last1": 0.4, "last3": 0.5, "last5": 0.6, "all": 0.6}
    d = S6.derived(lambda a: np.array([vals[a]]), vals)
    assert d["gap"][1][0] == pytest.approx(0.2) and d["gap_last"][1][0] == pytest.approx(0.1)
    assert d["kstar_top"][0] == 1 and d["kstar_random"][0] == 3
    assert d["all_minus_top1"][0] == pytest.approx(0.1)


def test_s6_third_pooled_gap_sign_and_shape():
    import numpy as np
    from actreg2 import factors_jobs as J
    from actreg2 import s6_third as T
    rng = np.random.RandomState(0)
    n = 36
    arrs = {m: {"top1": np.ones((1, 3, n)), "top3": np.ones((1, 3, n)),
                "random1": (rng.rand(3, 3, n) < 0.2).astype(float),
                "random3": (rng.rand(3, 3, n) < 0.2).astype(float)} for m in J.S6_MODELS}
    g = T.pooled_gap(arrs, b=200)
    assert g["pooled_gap_1_3"]["value"] > 0.7 and g["verdict"] == "held"
