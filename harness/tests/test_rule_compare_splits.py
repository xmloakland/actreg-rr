"""CPU tests for the split sensitivity (rule_compare_splits), tie (rule_compare_ties) and
lowest-safe-lr (rule_compare_lowlr) analyses of rule_compare.py.

Synthetic cases fix the split construction, the tie rule and the margin; the real-data
cases (read-only on the stored trees) check that the primary split reproduces the main
analysis pick for pick, pin the picks that change under the swapped and hard-V splits, and
check that a second run is byte-identical.

Run: cd D:/actreg_rr && C:/Users/yangx/miniconda3/envs/actreg2/python.exe -m pytest -q harness/tests/test_rule_compare_splits.py
"""
import json
import os
import sys

import numpy as np
import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HARNESS, "analysis"))

import rule_compare as RC  # noqa: E402
import rule_compare_data as D  # noqa: E402
import rule_compare_lowlr as LW  # noqa: E402
import rule_compare_rules as R  # noqa: E402
import rule_compare_splits as SP  # noqa: E402
import rule_compare_ties as TI  # noqa: E402
import select_config as sc  # noqa: E402

HAVE_RUNS = os.path.isdir(os.path.join(D.MAIN_TREE, "qwen3b", "cells")) and os.path.isdir(D.NEXT_TREE)
real = pytest.mark.skipif(not HAVE_RUNS, reason="stored run trees not on this machine")


# ----------------------------------------------------------------------------- synthetic
def _setting(lam, lr, v_pass, v_joint, t_pass, t_joint, fam="edit@probe"):
    row = [v_pass, v_joint, 0.0, t_pass, t_joint, 0.0, 3.0, 2.0, 0.0, 1.0]
    return {"key": ["m", fam, "probe", "sel", lam, lr], "model": "m", "fam": fam, "lam": lam, "lr": lr,
            "three": "." in fam, "layers": D.layers_of("qwen3b", fam), "seeds": [0, 1, 2], "n": 3,
            "runs": np.array([row] * 3, float)}


def test_splits_partition_the_tasks_by_difficulty():
    diff = D.task_difficulty()
    assert len(diff) == 66 and diff[:36] == ["easy"] * 36 and diff[36:51] == ["medium"] * 15
    assert diff[51:] == ["hard"] * 15
    sp = SP.splits(diff)
    for name, s in sp.items():
        assert sorted(s["V"] + s["T"]) == list(range(66)) and not set(s["V"]) & set(s["T"]), name
    assert sp["primary"]["V"] == list(range(30)) and sp["swapped"]["V"] == sp["primary"]["T"]
    assert sp["swapped"]["T"] == sp["primary"]["V"]
    assert sp["hardV"]["composition"] == {"V": {"easy": 18, "medium": 15, "hard": 0},
                                          "T": {"easy": 18, "medium": 0, "hard": 15}}
    assert sp["primary"]["composition"]["T"] == {"easy": 6, "medium": 15, "hard": 15}
    assert SP.splits(diff)["hardV"]["V"] == sp["hardV"]["V"]          # seeded, repeatable
    parts = SP.parts(diff)
    assert [len(parts[p]) for p in ("V_easy30", "T_easy", "T_medium", "T_hard")] == [30, 6, 15, 15]


def test_apply_split_reslices_the_same_records():
    recs = [(float(i % 2), 0.0, None, "g%d" % i) for i in range(66)]
    cells = {("m", "edit@probe", "probe", "sel", 1.0, 1e-3): {0: {"neutral": recs, "directive": recs, "arm": ("x", "y")}}}
    base = {"m": {"neutral": recs, "directive": recs}}
    c, b = D.apply_split(cells, base, ([0, 2], [1]))
    cell = c[("m", "edit@probe", "probe", "sel", 1.0, 1e-3)][0]
    assert cell["neutral"] == ([recs[0], recs[2]], [recs[1]]) and cell["arm"] == ("x", "y")
    assert b["m"]["directive"][1] == [recs[1]]


def test_toy_tie_rule_and_margin():
    A = _setting(1.0, 1e-3, .90, .70, .9, .7)       # best joint-win among the safe
    B = _setting(3.0, 3e-4, .85, .68, .8, .6)       # within 0.03, lower rate
    C = _setting(1.0, 3e-4, .85, .60, .8, .5)       # outside the band
    full = [D.summarize(c) for c in (A, B, C)]
    ctx = {"bV": .80, "bT": .80}
    m = TI.margin(full, ctx)
    assert m["objective"] == "V_directive" and m["pool"] == 3 and m["margin"] == pytest.approx(.02)
    assert (TI.r_tie(full, ctx)["lam"], TI.r_tie(full, ctx)["lr"]) == (3.0, 3e-4)
    assert (R.r_proposed(full, ctx)["lam"], R.r_proposed(full, ctx)["lr"]) == (1.0, 1e-3)
    rec = TI.group_record(full, ctx)
    assert rec["changed"] and rec["n_within_tie"] == 2 and rec["delta_T_neutral"] == pytest.approx(-.1)
    assert TI.r_tie(full, ctx, tie=0.01)["key"] == R.r_proposed(full, ctx)["key"]
    # nothing safe: the objective is V pass over all candidates
    m2 = TI.margin(full, {**ctx, "bV": .99})
    assert m2["objective"] == "V_neutral" and m2["margin"] == pytest.approx(.05)
    one = TI.margin(full[:1], ctx)
    assert one["margin"] is None and one["pool"] == 1


# ----------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def res():
    r, _ = RC.build()
    return r


@real
def test_real_primary_split_reproduces_the_main_analysis(res):
    prim = res["splits"]["runs"]["primary"]
    n = 0
    for m, mres in res["models"].items():
        assert set(prim[m]["groups"]) == set(mres["groups"])
        assert prim[m]["base"] == mres["base"]
        for name, g in mres["groups"].items():
            for r in R.RULES:
                a, b = g["rules"][r], prim[m]["groups"][name]["rules"][r]
                assert (a is None) == (b is None)
                if a is not None:
                    assert a["key"] == b["key"] and a["T_neutral"] == b["T_neutral"], (m, name, r)
                    n += 1
    assert n > 100


SWAPPED = {("sc2_3b", "edit plain"): (0.0, 3e-4), ("granite3b", "edit plain"): (0.0, 1e-3),
           ("qwen7b", "edit + ActReg"): (3.0, 1e-3)}
HARDV = {("qwen3b", "edit + ActReg"): (3.0, 1e-3), ("sc2_3b", "edit plain"): (0.0, 3e-4),
         ("granite3b", "edit plain"): (0.0, 1e-3), ("qwen7b", "edit + ActReg"): (1.0, 3e-4)}


@real
def test_real_split_variants_change_the_pinned_proposed_picks(res):
    sp = res["splits"]
    for name, want in (("swapped", SWAPPED), ("hardV", HARDV)):
        c = sp["compare"][name]
        got = {(x["model"], x["group"]): (x["variant_pick"]["lam"], x["variant_pick"]["lr"])
               for x in c["changes"] if x["rule"] == "R-proposed" and x["kind"] == "group"}
        assert got == want, name
        assert c["rules"]["R-proposed"]["n_changed"] == len(want) and c["rules"]["R-proposed"]["n_groups"] == 10
        assert c["rules"]["R-lowlr-safe"]["n_changed"] == 4 and c["rules"]["R-lowlr"]["n_changed"] == 2
    assert sp["compare"]["swapped"]["groups_only_in_primary"] == ["qwen7b / edit plain (escalated)",
                                                                  "qwen7b / edit + ActReg (escalated)"]
    d = sp["difficulty"]
    assert d["groups"]["qwen3b / LoRA plain"]["n_safe_V"] == 1 and d["groups"]["qwen3b / LoRA plain"]["n_safe_hard"] == 0
    assert d["rules"]["R-proposed"]["n_V_safe_but_hard_unsafe"] == 3 and d["rules"]["R-lowlr-safe"]["mean_hard_regret"] == \
        pytest.approx(d["rules"]["R-proposed"]["mean_hard_regret"])


@real
def test_real_ties_and_lowlr_safe_summaries(res):
    t = res["ties"]
    assert t["insample_summary"]["n_groups"] == 13 and t["insample_summary"]["n_changed"] == 0
    assert t["oos_summary"]["n_groups"] == 16 and t["oos_summary"]["n_changed"] == 4
    assert all(r["margin"] is None or r["margin"] >= 0 for r in t["insample"].values())
    lw = res["lowlr_safe"]
    p = lw["pooled"]
    assert p["R-lowlr-safe"]["n_groups"] == 10 and p["R-lowlr-safe"]["unsafe_T"] == p["R-proposed"]["unsafe_T"] == 4
    assert p["R-lowlr-safe"]["mean_T_neutral"] == pytest.approx(p["R-safety"]["mean_T_neutral"])
    assert p["R-lowlr-safe"]["agree_proposed"] == pytest.approx(0.9)
    assert p["R-lowlr"]["mean_regret_pass"] < p["R-lowlr-safe"]["mean_regret_pass"]
    a = lw["advantage"]
    assert a["safe_V"] == pytest.approx(0.0) and [x["group"] for x in a["groups_no_safe_V"]] == ["edit plain"]
    assert a["groups_no_safe_V"][0]["model"] == "sc2_3b" and a["no_safe_V"] > 0.2
    assert sum(not d["all_agree"] for d in lw["diffs"]) == 5            # 2 groups + 3 escalated
    assert sum(not d["all_agree"] for d in lw["diffs"] if d["kind"] == "group") == 2


@real
def test_real_split_and_tie_analyses_are_deterministic():
    full = D.load_full(["sc2_3b"])
    a = SP.analyse(["sc2_3b"], full[:2])
    b = SP.analyse(["sc2_3b"], full[:2])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    r1, _ = RC.build(["sc2_3b"])
    r2, _ = RC.build(["sc2_3b"])
    for k in ("ties", "lowlr_safe", "splits"):
        assert json.dumps(r1[k], sort_keys=True) == json.dumps(r2[k], sort_keys=True), k
    assert LW.THREE == ["R-proposed", "R-lowlr-safe", "R-lowlr"]
