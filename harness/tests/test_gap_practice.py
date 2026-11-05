"""CPU tests for actreg2.gap_practice (K-B): the two computable practitioner criteria and the
prediction checks on toy inputs; the real-data run is checked through its stored report."""
import json
import math
import os

import pytest

from actreg2 import gap_practice as P


def test_default_rate_maps_2e4_to_nearest_log_grid_rate():
    assert P.default_rate([1e-4, 3e-4, 1e-3]) == 3e-4
    assert P.default_rate([3e-4, 1e-3]) == 3e-4
    assert P.default_rate([1e-4, 1e-3]) == 1e-4
    assert P.default_rate([1e-4, 4e-4]) == 1e-4            # log-equidistant: ties to the lower
    assert P.default_rate([]) is None


def _s(lr, lam, three=False):
    return {"lr": lr, "lam": lam, "three": three, "key": [lr, lam, three]}


def test_r_default_picks_smallest_lambda_one_edit():
    S = [_s(3e-4, 3.0), _s(3e-4, 1.0), _s(3e-4, 0.3, True), _s(1e-3, 0.3)]
    assert P.r_default(S, {})["lam"] == 1.0
    assert P.r_default([_s(1e-3, 1.0, True), _s(3e-4, 1.0, True)], {}) is None


def test_late_loss():
    trace = [9, 9, 9, 9, 9, 1, 2, 3, 4, 5]
    assert P.late_loss(trace, 6) == pytest.approx(3.5)
    assert math.isnan(P.late_loss(None, 1.0))
    assert math.isnan(P.late_loss([], 1.0))


def test_late_loss_reader(tmp_path):
    (tmp_path / "arm.json").write_text(json.dumps(
        {"diag": {"loss_trace_every20": [0] * 5 + [2] * 5, "loss_final": 2.0}}), encoding="utf-8")
    read = P.late_loss_reader({})
    assert read(str(tmp_path), "arm") == pytest.approx(2.0)
    assert math.isnan(read(str(tmp_path), "missing"))


def test_pb2_thresholds():
    def res(u_late, p_late):
        return {"summary": {"rules": {"R-loss": {"unsafe_T": u_late, "mean_T_neutral": p_late},
                                      "R-proposed": {"unsafe_T": 4, "mean_T_neutral": 0.49}}}}
    assert P.pb2(res(6, 0.44))["held"]
    assert not P.pb2(res(5, 0.40))["held"]
    assert not P.pb2(res(8, 0.45))["held"]


def test_pb3_not_evaluable_below_coverage():
    low = {"lr": 1e-4, "lam": 0, "T_neutral": 0.5, "unsafe_T": False, "source": "s1b"}
    g = {"g%d" % i: {"rules": {"P-default": None, "R-lowlr-safe": low}} for i in range(16)}
    out = P.pb3({"confirm_oos": {"outcomes": {"groups": g}}})
    assert out["held"] is None and out["verdict"] == "not evaluable"
    assert len(out["uncovered"]) == 16


REPORT = os.path.join(P.OUT_DIR, "report.json")


@pytest.mark.skipif(not os.path.exists(REPORT), reason="K-B report not generated")
def test_stored_report_checks():
    with open(REPORT, encoding="utf-8") as fh:
        r = json.load(fh)
    assert r["reference_reproduces_stored"]["ok"]
    assert r["PB1"]["n_groups"] == 10
