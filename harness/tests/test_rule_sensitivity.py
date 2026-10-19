"""CPU tests for harness/analysis/rule_sensitivity.py and cost.py.

Synthetic cases check the rule and its sensitivity to the size of V; the real-data cases
read a few stored files (read-only) and assert properties that must hold.
"""
import json
import os
import sys

import numpy as np
import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HARNESS, "analysis"))

import cost as C  # noqa: E402
import rule_sensitivity as RS  # noqa: E402
import select_config as sc  # noqa: E402

PY = r"C:\Users\yangx\miniconda3\envs\actreg2\python.exe"
HAVE_RUNS = os.path.isdir(os.path.join(sc.MAIN, "qwen3b", "cells")) and os.path.isdir(RS.NEXT_TREE)
CONFIRM_LEDGER = C.LEDGERS["confirm"]


# ----------------------------------------------------------------------------- synthetic
def _vec(mask_pass: np.ndarray, joint: float) -> dict:
    return {"pass": mask_pass.astype(float), "joint": np.full(len(mask_pass), joint)}


def _cell(v_pass: np.ndarray, v_joint: float, t_pass: float, t_joint: float,
          v_dir_pass: float = 0.5, seeds=(1, 2)) -> dict:
    """A setting with identical runs: V per-task vectors, constant T outcomes."""
    tp = np.full(36, t_pass)
    v_dir = _vec(np.full(30, v_dir_pass), v_joint)
    return {s: {"neutral": (_vec(v_pass, 0.0), {"pass": tp, "joint": np.zeros(36)}),
                "directive": (v_dir, {"pass": tp, "joint": np.full(36, t_joint)})}
            for s in seeds}


def _base(v_pass: np.ndarray) -> dict:
    return {"neutral": (_vec(v_pass, 0.0), {"pass": np.ones(36), "joint": np.zeros(36)}),
            "directive": (_vec(np.ones(30), 0.5), {"pass": np.ones(36), "joint": np.ones(36)})}


def _synthetic() -> tuple:
    """Group 'edit + ActReg': A is safe on the whole V with joint .5; B fails exactly the
    last ten validation tasks (V pass 20/30) and has joint .9."""
    base = {"m": _base(np.ones(30))}
    a_pass, b_pass = np.ones(30), np.r_[np.ones(20), np.zeros(10)]
    cells = {("m", "edit@probe", "probe", "sel", 1.0, 1e-3): _cell(a_pass, .5, .80, .40),
             ("m", "edit@probe", "probe", "sel", 3.0, 1e-3): _cell(b_pass, .9, .30, .70, .9),
             ("m", "edit@probe", "probe", "sat", 3.0, 1e-3): _cell(a_pass, .99, .1, .1),
             ("m", "edit@probe", "sham", "sel", 3.0, 1e-3): _cell(a_pass, .99, .1, .1)}
    return cells, base


def test_rule_selects_safe_setting_with_highest_joint():
    cells, base = _synthetic()
    full = np.arange(30)
    pk = RS.run_rule(cells, base, "m", full, 0.05, "joint")
    assert list(pk) == ["edit + ActReg"]          # sat and sham are never candidates
    p = pk["edit + ActReg"]
    assert (p["lam"], p["lr"], p["safe"], p["n_settings"], p["n_safe"]) == (1.0, 1e-3, True, 2, 1)
    assert p["T_neutral"] == pytest.approx(.80) and p["T_directive"] == pytest.approx(.40)
    # a margin wide enough makes B safe and its higher joint wins
    p = RS.run_rule(cells, base, "m", full, 0.40, "joint")["edit + ActReg"]
    assert (p["lam"], p["n_safe"]) == (3.0, 2)
    # directive pass rate as objective: B has the higher directive pass only when safe
    p = RS.run_rule(cells, base, "m", full, 0.05, "pass")["edit + ActReg"]
    assert p["lam"] == 1.0


def test_no_safe_setting_falls_back_to_max_v_pass():
    cells, base = _synthetic()
    base["m"] = _base(np.ones(30))
    for k in cells:
        for s in cells[k].values():
            s["neutral"][0]["pass"][:] *= 0.5          # nothing is within the margin now
    p = RS.run_rule(cells, base, "m", np.arange(30), 0.05, "joint")["edit + ActReg"]
    assert p["safe"] is False and p["n_safe"] == 0 and p["lam"] == 1.0   # A: .5 > B: .33


def test_shrinking_v_changes_selection():
    cells, base = _synthetic()
    full, first10 = np.arange(30), np.arange(10)
    assert RS.run_rule(cells, base, "m", full, 0.05, "joint")["edit + ActReg"]["lam"] == 1.0
    assert RS.run_rule(cells, base, "m", first10, 0.05, "joint")["edit + ActReg"]["lam"] == 3.0
    paper = RS.run_rule(cells, base, "m", full, 0.05, "joint")
    subsets = {10: [first10, np.arange(20, 30)]}
    s = RS.subset_scan(cells, base, {"m": paper}, subsets)["m"]["edit + ActReg"]["10"]
    assert s["n_resamples"] == 2 and s["share_paper"] == pytest.approx(0.5)
    assert s["T_neutral"]["median"] == pytest.approx((.80 + .30) / 2)
    assert set(s["selections"]) == {"lam1_lr0.001", "lam3_lr0.001"}


def test_draw_subsets_is_deterministic_and_valid():
    a = RS.draw_subsets((10, 25), 5, 7)
    b = RS.draw_subsets((10, 25), 5, 7)
    for k in (10, 25):
        assert len(a[k]) == 5
        for x, y in zip(a[k], b[k]):
            assert np.array_equal(x, y) and len(np.unique(x)) == k
            assert x.min() >= 0 and x.max() < sc.N_VAL and np.all(np.diff(x) > 0)


# ----------------------------------------------------------------------------- real data
@pytest.mark.skipif(not HAVE_RUNS, reason="stored run trees not on this machine")
def test_real_qwen3b_full_v_matches_select_config_json():
    with open(RS.REF_JSON, encoding="utf-8") as fh:
        ref = json.load(fh)["qwen3b"]
    cells, base = RS.load_tasks(["qwen3b"])
    assert all(k[0] == "qwen3b" for k in cells) and set(base) == {"qwen3b"}
    full = np.arange(sc.N_VAL)
    bV = float(np.mean(base["qwen3b"]["neutral"][0]["pass"]))
    assert bV == pytest.approx(ref["base"]["V_pass"], abs=1e-12)
    picks = RS.run_rule(cells, base, "qwen3b", full, sc.DELTA, "joint")
    assert set(picks) == set(ref["pick"])
    for g, p in picks.items():
        r = ref["pick"][g]
        assert (p["lam"], p["lr"]) == (r["lam"], r["lr"]), g
        assert (p["n"], p["n_settings"], p["n_safe"], p["safe"]) == (
            r["n"], r["n_settings"], r["n_safe"], r["safe"]), g
        for k in ("V_neutral", "V_directive", "T_neutral", "T_directive"):
            assert p[k] == pytest.approx(r[k], abs=1e-9), (g, k)
        # the mean over runs recomputed from the stored per-run values of the reference
        xs = list(r["T_neutral_xs"].values())
        assert p["T_neutral"] == pytest.approx(np.mean(xs), abs=1e-9)
        assert 0.0 <= p["T_neutral"] <= 1.0 and 0.0 <= p["V_directive"] <= 1.0


@pytest.mark.skipif(not HAVE_RUNS, reason="stored run trees not on this machine")
def test_real_split_keeps_66_tasks_in_order():
    cells, base = RS.load_tasks(["qwen3b"])
    v, t = base["qwen3b"]["neutral"]
    assert len(v["pass"]) == sc.N_VAL and len(t["pass"]) == 66 - sc.N_VAL
    for cell in list(cells.values())[:5]:
        for runs in cell.values():
            for pr in runs.values():
                assert len(pr[0]["pass"]) == sc.N_VAL and len(pr[1]["joint"]) == 36
                assert set(np.unique(pr[0]["pass"])) <= {0.0, 1.0}


# ----------------------------------------------------------------------------- cost
def _line(kind, key, sec, **kw):
    return {"t": "2026-01-01T00:00:00", "kind": kind, "key": key, "sec": sec,
            "smoke": False, **kw}


def test_cost_synthetic_ledger():
    run_a, run_b = "nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003__s400", \
                   "nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.0003__s500"
    entries = [_line("nx_train", run_a, 30.0, vram_gb=8.0),
               _line("nx_train", run_b, 60.0, vram_gb=9.0),
               _line("nx_eval", "cfV__%s__neutral" % run_a, 100.0),
               _line("nx_eval", "cfV__%s__directive" % run_a, 110.0),
               _line("nx_eval", "cfT__%s__neutral" % run_b, 200.0),
               _line("nx_eval", "cfA__base-qwen3b__neutral", 300.0),
               {**_line("nx_train", run_b, 999.0), "smoke": True},
               {"t": "x", "kind": "cf_selected", "model": "qwen3b", "picks": {}}]
    s = C.summarize_ledger(entries)
    r = s["models"]["qwen3b"]
    assert s["n_smoke_skipped"] == 1 and set(s["models"]) == {"qwen3b"}
    assert (r["n_train"], r["n_eval"], r["n_eval_by_set"]) == (2, 4, {"V": 2, "T": 1, "A": 1})
    assert r["train_sec"] == 90.0 and r["eval_sec"] == 710.0 and r["vram_gb_max"] == 9.0
    assert r["gpu_h"] == pytest.approx(800.0 / 3600)
    assert (r["sel_n_train"], r["sel_n_eval"]) == (1, 2)
    assert r["selection_h"] == pytest.approx((30.0 + 210.0) / 3600)
    assert s["all"]["gpu_h"] == pytest.approx(r["gpu_h"])


def test_model_of_key_forms():
    assert C.model_of({"key": "qwen3b__F1__task__nogate__lam0__lr0.001__s50"}) == "qwen3b"
    assert C.model_of({"key": "bench__base__neutral", "model": "sc2_3b"}) == "sc2_3b"
    nx = "nx__granite3b__F1@L15__syn__task__nogate__lam0__lr0.0001__s400"
    assert C.model_of({"key": nx}) == "granite3b"
    cf = "cfV__nx__qwen7b__F2@all__syn__probe__sel__lam1__lr0.001__s401__neutral"
    assert C.model_of({"key": cf}) == "qwen7b"
    assert C.model_of({"key": "cfA__base-qwen7b__directive"}) == "qwen7b"
    dev = "dev__qwen3b__F2__task__nogate__lam0__lr0.0003__s60__neutral"
    assert C.model_of({"key": dev}) == "qwen3b"
    assert C.model_of({"key": "nxbench__base__neutral"}) == "unattributed"
    assert C.eval_class("cfV__x__neutral") == "V" and C.eval_class("bench__base__neutral") == "A"
    assert C.run_key_of_cell("cfT__nx__a__b__s500__directive") == "nx__a__b__s500"
    assert C.finish(C._empty())["selection_h"] != C.finish(C._empty())["selection_h"]  # NaN


@pytest.mark.skipif(not os.path.exists(CONFIRM_LEDGER), reason="confirm ledger not on this machine")
def test_cost_real_confirm_ledger_is_consistent():
    entries = C.read_ledger(CONFIRM_LEDGER)
    s = C.summarize_ledger(entries)
    assert set(s["models"]) <= set(C.MODELS)
    train_keys = {e["key"] for e in entries if e["kind"] == "nx_train"}
    v_runs = {C.run_key_of_cell(e["key"]) for e in entries
              if e["kind"] == "nx_eval" and C.eval_class(e["key"]) == "V"}
    assert v_runs <= train_keys                       # every cfV cell scores a ledgered run
    total_sec = sum(float(e["sec"]) for e in entries
                    if e["kind"] in C.TRAIN_KINDS | C.EVAL_KINDS and not e.get("smoke"))
    by_model = sum(r["train_sec"] + r["eval_sec"] for r in s["models"].values())
    assert by_model == pytest.approx(total_sec, abs=1e-6)
    assert s["all"]["gpu_h"] == pytest.approx(total_sec / 3600)
    for r in s["models"].values():
        assert sum(r["n_eval_by_set"].values()) == r["n_eval"]
        assert 0 < r["selection_h"] < r["gpu_h"]
        assert r["sel_n_train"] <= r["n_train"] and r["sel_n_eval"] <= r["n_eval"]
    assert C.gpu_name()["name"] != "unknown"
