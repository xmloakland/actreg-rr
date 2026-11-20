"""CPU tests for harness/analysis/rule_compare.py (and its _data / _rules modules).

Synthetic cases fix every rule's answer on a toy candidate set; the real-data cases read the
stored run trees (read-only) and check the invariants the comparison rests on: R-proposed
reproduces select_config.json on every model and group, the oracles bound the rules on their
axis, R-none is the plain mean, the inherited simulation equals the calibration files'
own choice, and the outputs are deterministic.

Run: cd D:/actreg_rr && C:/Users/yangx/miniconda3/envs/actreg2/python.exe -m pytest -q harness/tests/test_rule_compare.py
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HARNESS, "analysis"))

import rule_compare as RC  # noqa: E402
import rule_compare_data as D  # noqa: E402
import rule_compare_oos as O  # noqa: E402
import rule_compare_rules as R  # noqa: E402
import select_config as sc  # noqa: E402

HAVE_RUNS = os.path.isdir(os.path.join(D.MAIN_TREE, "qwen3b", "cells")) and os.path.isdir(D.NEXT_TREE)
real = pytest.mark.skipif(not HAVE_RUNS, reason="stored run trees not on this machine")


# ----------------------------------------------------------------------------- synthetic
def _setting(lam, lr, v_pass, v_joint, v_unch, t_pass, t_joint, fam="edit@probe", n=3, loss=1.0):
    row = [v_pass, v_joint, v_unch, t_pass, t_joint, 0.0, 3.0, 2.0, 0.0, loss]   # red_sum 3 over 2 passing
    return {"key": ["m", fam, "probe", "sel", lam, lr], "model": "m", "fam": fam, "lam": lam,
            "lr": lr, "three": "." in fam, "layers": D.layers_of("qwen3b", fam),
            "seeds": list(range(n)), "n": n, "runs": np.array([row] * n, float),
            "line_T": D.collapse_line(0.80)}   # base T pass of the toy groups


def _toy():
    """Base V pass 0.80, T pass 0.80. Safe on V (>= 0.75): A, B, C. T-safe: A, C."""
    A = _setting(1.0, 1e-3, .80, .50, .9, .85, .40, loss=.05)   # lowest loss
    B = _setting(3.0, 1e-3, .78, .70, .6, .70, .90, loss=.20)
    C = _setting(1.0, 3e-4, .90, .60, .3, .90, .60, loss=.30)
    Dd = _setting(3.0, 3e-4, .60, .95, .1, .50, .95, loss=.10)
    ctx = {"bV": .80, "bT": .80, "inherited": {"lam": 3.0, "lr": 1e-3}}
    return [A, B, C, Dd], ctx


def test_toy_every_rule_has_the_expected_answer():
    cands, ctx = _toy()
    full = [D.summarize(c) for c in cands]
    p = R.apply_rules(full, ctx)
    want = {"R-inherited": (3.0, 1e-3), "R-proposed": (3.0, 1e-3), "R-rewrite": (1.0, 3e-4),
            "R-safety": (1.0, 3e-4), "R-usefulness": (3.0, 3e-4), "R-lowlr": (1.0, 3e-4),
            "R-lowlr-safe": (1.0, 3e-4), "R-loss": (1.0, 1e-3), "oracle_pass": (1.0, 3e-4),
            "oracle_joint": (1.0, 3e-4)}
    for r, (lam, lr) in want.items():
        assert (p[r]["lam"], p[r]["lr"]) == (lam, lr), r
    assert p["R-none"]["loss"] == pytest.approx((.05 + .20 + .30 + .10) / 4)
    # a run without a sidecar value is left out of the mean; a candidate with none is not pickable
    A2 = _setting(1.0, 1e-3, .80, .50, .9, .85, .40, loss=.05)
    A2["runs"][0, 9] = float("nan")
    sA = D.summarize(A2)
    assert sA["loss"] == pytest.approx(.05) and sA["n_loss_missing"] == 1
    nan_only = [D.summarize(_setting(1.0, 1e-3, .8, .5, 0, .8, .5, loss=float("nan")))]
    assert R.r_loss(nan_only, ctx) is None and nan_only[0]["n_loss_missing"] == 3
    # a subset of rules (the out-of-sample mode) and the OOS tie-break on loss
    sub = R.apply_rules(full, ctx, R.OOS_RULES)
    assert set(sub) == set(R.OOS_RULES) and sub["R-loss"]["key"] == p["R-loss"]["key"]
    assert p["R-none"]["T_neutral"] == pytest.approx((.85 + .70 + .90 + .50) / 4)
    assert p["R-none"]["T_directive"] == pytest.approx((.40 + .90 + .60 + .95) / 4)
    assert p["R-none"]["n"] == 12 and p["R-none"]["key"] is None
    o = R.outcome(p["R-proposed"], p, ctx)
    assert o["regret_pass"] == pytest.approx(.20) and o["regret_joint"] == pytest.approx(-.30)
    assert o["unsafe_T"] is True and o["safe_V"] is True and o["lcom4"] == pytest.approx(1.5)
    assert R.flags(full, ctx) == {"n_safe_V": 3, "n_rewrite_ok_V": 1, "n_safe_T": 2}
    # no safe setting at all: fallback to max V pass for R-proposed and R-rewrite
    p2 = R.apply_rules(full, {**ctx, "bV": .99})
    assert (p2["R-proposed"]["lam"], p2["R-proposed"]["lr"]) == (1.0, 3e-4)
    assert (p2["R-rewrite"]["lam"], p2["R-rewrite"]["lr"]) == (1.0, 3e-4)
    # safe set non-empty but nothing rewrite-ok: R-rewrite returns R-proposed's pick
    full2 = [dict(f, V_unchanged=.9) for f in full]
    assert R.r_rewrite(full2, ctx)["key"] == R.r_proposed(full2, ctx)["key"]
    # inherited setting absent from the candidate set -> None
    assert R.r_inherited(full, {**ctx, "inherited": {"lam": 10.0, "lr": 1e-3}}) is None


def test_toy_lowest_safe_lr_differs_from_the_unconstrained_lowest_lr():
    """Base V pass 0.80. A (lr 1e-3) is safe; E (lr 1e-4) has the lowest rate but is unsafe
    on V; F (lr 3e-4) is unsafe too. Unconstrained: E; safe: A; no safe set: max V pass."""
    A = _setting(1.0, 1e-3, .80, .50, .9, .85, .40)
    E = _setting(1.0, 1e-4, .50, .70, .9, .40, .60)
    F = _setting(3.0, 3e-4, .70, .90, .9, .60, .80)
    full = [D.summarize(c) for c in (A, E, F)]
    ctx = {"bV": .80, "bT": .80}
    assert (R.r_lowlr(full, ctx)["lam"], R.r_lowlr(full, ctx)["lr"]) == (1.0, 1e-4)
    assert (R.r_lowlr_safe(full, ctx)["lam"], R.r_lowlr_safe(full, ctx)["lr"]) == (1.0, 1e-3)
    assert R.r_lowlr_safe(full, ctx)["key"] == R.r_proposed(full, ctx)["key"]
    # two safe settings at the lowest safe rate: the higher V pass wins
    G = _setting(3.0, 1e-3, .78, .95, .9, .70, .90)
    full2 = [D.summarize(c) for c in (A, E, F, G)]
    assert (R.r_lowlr_safe(full2, ctx)["lam"], R.r_lowlr_safe(full2, ctx)["lr"]) == (1.0, 1e-3)
    assert (R.r_proposed(full2, ctx)["lam"], R.r_proposed(full2, ctx)["lr"]) == (3.0, 1e-3)
    # nothing safe: the proposed rule's fallback (max V pass), not the lowest rate
    nosafe = R.r_lowlr_safe(full, {**ctx, "bV": .99})
    assert (nosafe["lam"], nosafe["lr"]) == (1.0, 1e-3) and R.r_lowlr(full, {**ctx, "bV": .99})["lr"] == 1e-4
    assert "R-lowlr-safe" in R.SELECTORS and "R-lowlr-safe" in R.OOS_RULES and "R-lowlr-safe" in R.PICKERS


def test_toy_tie_break_prefers_one_edit_then_smaller_lambda_then_lower_lr():
    S = [D.summarize(_setting(3.0, 1e-3, .9, .5, 0, .9, .5)),
         D.summarize(_setting(1.0, 1e-3, .9, .5, 0, .9, .5)),
         D.summarize(_setting(1.0, 3e-4, .9, .5, 0, .9, .5)),
         D.summarize(_setting(1.0, 3e-4, .9, .5, 0, .9, .5, fam="edit@L15.20.25"))]
    p = R.pick_max(S, "V_directive")
    assert (p["lam"], p["lr"], p["three"]) == (1.0, 3e-4, False)
    assert R.oracle_joint(S, {"bT": .99})["three"] is False   # no T-safe: falls to all, same tie-break


def test_toy_bootstrap_and_curve_are_stable_on_constant_runs():
    cands, ctx = _toy()
    full = [D.summarize(c) for c in cands]
    picks = R.apply_rules(full, ctx)
    b = R.bootstrap(cands, full, ctx, picks, np.random.default_rng(0), B=50)
    for r in R.RULES:
        assert b[r]["B"] == 50 and b[r]["share_full_pick"] == 1.0
        assert b[r]["T_neutral_ci"][0] == pytest.approx(picks[r]["T_neutral"])
        assert len(b[r]["_regret_joint_draws"]) == 50
    assert b["oracle_joint"]["hit_oracle_joint"] == 1.0 and b["R-proposed"]["hit_oracle_joint"] == 0.0
    rows = R.budget_curve(full, ctx, np.random.default_rng(0), B=40)
    assert len(rows) == 4 * len(R.RULES)
    top = {r["rule"]: r for r in rows if r["k"] == 4}
    for r in R.RULES:
        assert top[r]["E_T_directive"] == pytest.approx(picks[r]["T_directive"])
    k1 = {r["rule"]: r for r in rows if r["k"] == 1}
    assert k1["R-inherited"]["n_valid"] < 40 and k1["R-proposed"]["n_valid"] == 40
    agree = R.agreement([{r: R.outcome(picks[r], picks, ctx) for r in R.RULES}])
    assert agree["R-proposed"]["R-inherited"]["share"] == 1.0
    assert agree["R-proposed"]["R-rewrite"]["share"] == 0.0


def test_toy_escalation_builds_an_escalated_group():
    one = [_setting(1.0, 1e-3, .5, .5, 0, .5, .5), _setting(3.0, 1e-3, .6, .6, 0, .6, .6)]
    three = [_setting(3.0, 1e-3, .9, .7, 0, .9, .7, fam="edit@L15.20.25")]
    groups = {g: [] for g in sc.GROUPS}
    groups["edit + ActReg"], groups["3 edits + ActReg"] = one, three
    names = [(n, k, len(c)) for n, _, c, k in D.analysis_groups(groups, .9)]
    assert names == [("edit + ActReg", "group", 2), ("3 edits + ActReg", "group", 1),
                     ("edit + ActReg (escalated)", "escalated", 3)]
    S = [D.summarize(s) for s in one + three]
    assert R.r_proposed(S, {"bV": .9})["three"] is True
    assert R.r_proposed([D.summarize(s) for s in one], {"bV": .9})["lam"] == 3.0   # fallback max V pass
    assert not D.analysis_groups({**groups, "edit + ActReg": one}, .5)[-1][3] == "escalated"


def test_calib_pick_follows_grid_order_on_ties():
    calib = {"grid": [{"lambda": .3, "lr": 1e-3, "joint": 1.0, "mean_red": 1.0},
                      {"lambda": 1.0, "lr": 1e-3, "joint": 1.0, "mean_red": 1.0},
                      {"lambda": 3.0, "lr": 1e-3, "joint": 1.0, "mean_red": 1.2}]}
    assert D.calib_pick(calib, {(.3, 1e-3), (1.0, 1e-3), (3.0, 1e-3)}) == (3.0, 1e-3)
    assert D.calib_pick(calib, {(.3, 1e-3), (1.0, 1e-3)}) == (.3, 1e-3)
    assert D.calib_pick(calib, {(10.0, 1e-3)}) is None


# ----------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def real_groups():
    cells, base, manifest = D.load_raw()
    out = {}
    for m in sc.MODELS:
        bs = D.base_scores(base, m)
        groups = D.settings_by_group(m, cells, base)
        spec = D.inherited_spec(m, groups)
        out[m] = {"base": bs, "groups": groups, "spec": spec, "analysis": []}
        for name, approach, cands, kind in D.analysis_groups(groups, bs["V_pass"]):
            full = [D.summarize(c) for c in cands]
            ctx = {"bV": bs["V_pass"], "bT": bs["T_pass"], "inherited": spec.get(approach)}
            out[m]["analysis"].append((name, kind, full, ctx, R.apply_rules(full, ctx)))
    return out, manifest


@pytest.fixture(scope="module")
def regenerated_select_config(tmp_path_factory):
    """select_config.py rerun with the moved next tree, as `--json <scratch>` would."""
    path = str(tmp_path_factory.mktemp("sc") / "select_config.json")
    saved = (sc.NEXT, sys.argv)
    sc.NEXT, sys.argv = D.NEXT_TREE, ["select_config.py", "--json", path]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sc.main()
    finally:
        sc.NEXT, sys.argv = saved
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@real
def test_real_proposed_reproduces_select_config_on_every_model_and_group(real_groups, regenerated_select_config):
    with open(RC.REF_JSON, encoding="utf-8") as fh:
        stored = json.load(fh)
    fresh = regenerated_select_config
    out, _ = real_groups
    n = 0
    for m in sc.MODELS:
        assert set(stored[m]["pick"]) == set(fresh[m]["pick"])
        for name, kind, full, ctx, p in out[m]["analysis"]:
            if kind != "group":
                continue
            for ref in (stored, fresh):
                r = ref[m]["pick"][name]
                assert (p["R-proposed"]["lam"], p["R-proposed"]["lr"]) == (r["lam"], r["lr"]), (m, name)
                assert len(full) == r["n_settings"] and R.flags(full, ctx)["n_safe_V"] == r["n_safe"], (m, name)
                assert p["R-proposed"]["T_neutral"] == pytest.approx(r["T_neutral"], abs=1e-9)
                assert p["R-proposed"]["V_directive"] == pytest.approx(r["V_directive"], abs=1e-9)
            n += 1
    assert n == 16


LOWLR_SAFE_PICKS = {("qwen3b", "edit plain"): (0.0, 3e-4), ("qwen3b", "edit + ActReg"): (3.0, 3e-4),
                    ("qwen3b", "LoRA plain"): (0.0, 3e-4), ("qwen3b", "LoRA + ActReg"): (0.3, 3e-4),
                    ("sc2_3b", "edit plain"): (0.0, 1e-3), ("sc2_3b", "edit + ActReg"): (3.0, 3e-4),
                    ("granite3b", "edit plain"): (0.0, 3e-4), ("granite3b", "edit + ActReg"): (10.0, 3e-4),
                    ("qwen7b", "edit plain"): (0.0, 3e-4), ("qwen7b", "edit + ActReg"): (3.0, 3e-4)}


@real
def test_real_lowest_safe_lr_picks_on_the_stored_cells(real_groups):
    """The rule the manuscript describes: on the 10 multi-candidate groups it equals the
    safety-only pick everywhere, differs from the proposed rule only on the StarCoder2 edit
    with ActReg (lambda 3 against 10 at the same rate), and differs from the unconstrained
    lowest lr exactly where no candidate is safe on V (the StarCoder2 plain edit)."""
    out, _ = real_groups
    seen = 0
    for m in sc.MODELS:
        for name, kind, full, ctx, p in out[m]["analysis"]:
            if kind != "group" or len(full) < 2:
                continue
            ls = p["R-lowlr-safe"]
            assert (ls["lam"], ls["lr"]) == LOWLR_SAFE_PICKS[(m, name)], (m, name)
            assert ls["key"] == p["R-safety"]["key"], (m, name)
            n_safe = R.flags(full, ctx)["n_safe_V"]
            if n_safe:
                assert ls["V_neutral"] >= ctx["bV"] - D.DELTA - D.TOL
                assert ls["lr"] == min(s["lr"] for s in R.safe_set(full, ctx))
            else:
                assert ls["key"] == p["R-proposed"]["key"], (m, name)
            assert (ls["key"] != p["R-proposed"]["key"]) == ((m, name) == ("sc2_3b", "edit + ActReg"))
            assert (ls["key"] != p["R-lowlr"]["key"]) == ((m, name) == ("sc2_3b", "edit plain"))
            seen += 1
    assert seen == 10


@real
def test_real_oracles_bound_every_rule_on_their_axis(real_groups):
    out, _ = real_groups
    for m in sc.MODELS:
        for name, kind, full, ctx, p in out[m]["analysis"]:
            op, oj = p["oracle_pass"], p["oracle_joint"]
            tsafe = [s for s in full if s["T_neutral"] >= ctx["bT"] - D.DELTA - D.TOL]
            for r in R.RULES:
                if p[r] is None:
                    continue
                assert op["T_neutral"] >= p[r]["T_neutral"] - D.TOL, (m, name, r)
                if not tsafe or p[r]["T_neutral"] >= ctx["bT"] - D.DELTA - D.TOL:
                    assert oj["T_directive"] >= p[r]["T_directive"] - D.TOL, (m, name, r)
            assert oj["T_directive"] == max(s["T_directive"] for s in (tsafe or full))


@real
def test_real_none_is_the_plain_mean_over_candidates(real_groups):
    out, _ = real_groups
    for m in sc.MODELS:
        for name, kind, full, ctx, p in out[m]["analysis"]:
            for k in ("T_neutral", "T_directive", "V_neutral", "collapsed", "unchanged"):
                assert p["R-none"][k] == pytest.approx(np.mean([s[k] for s in full]), abs=1e-12), (m, name, k)
            assert p["R-none"]["n"] == sum(s["n"] for s in full)


@real
def test_real_inherited_simulation_matches_the_calibration_files(real_groups):
    out, _ = real_groups
    for m in sc.MODELS:
        spec = out[m]["spec"]
        for a, s in spec.items():
            if "calib_chosen" in s:
                assert s["equals_calib_chosen"] and [s["lam"], s["lr"]] == s["calib_chosen"], (m, a)
            elif a.endswith("ActReg"):
                assert (m, a) in D.DOCUMENTED
    assert (spec_of(out, "sc2_3b")["lam"], spec_of(out, "granite3b")["lam"], spec_of(out, "qwen7b")["lam"],
            spec_of(out, "qwen3b")["lam"]) == (0.3, 1.0, 1.0, 3.0)      # tab:transfer
    assert all(spec_of(out, m)["lr"] == 1e-3 for m in sc.MODELS)
    assert (out["qwen3b"]["spec"]["LoRA + ActReg"]["lam"], out["qwen3b"]["spec"]["LoRA + ActReg"]["lr"]) == (0.3, 3e-4)


def spec_of(out, m):
    return out[m]["spec"]["edit + ActReg"]


@real
def test_real_candidates_have_both_prompts_and_enough_runs(real_groups):
    out, manifest = real_groups
    for m in sc.MODELS:
        assert manifest["models"][m]["main"]["n_cells"] > 0 and manifest["models"][m]["next"]["n_cells"] > 0
        for name, kind, full, ctx, p in out[m]["analysis"]:
            for s in full:
                assert s["n"] >= D.MIN_RUNS and 0 <= s["unchanged"] <= 1 and 0 <= s["collapsed"] <= 1
    assert manifest["hashes"][os.path.join(D.MAIN_TREE, "RESULTS.json").replace("\\", "/")] is not None


@real
def test_real_loss_sidecars_cover_every_candidate_run(real_groups):
    out, _ = real_groups
    for m in sc.MODELS:
        cov = D.loss_coverage(out[m]["groups"])
        assert cov["n_runs"] > 0 and cov["n_loss_missing"] == 0, (m, cov)
        for name, kind, full, ctx, p in out[m]["analysis"]:
            assert p["R-loss"] is not None and all(s["loss"] == s["loss"] and s["loss"] > 0 for s in full)


@pytest.mark.skipif(not os.path.isdir(os.path.join(O.CONFIRM_TREE, "qwen3b", "cells")),
                    reason="confirm tree not on this machine")
def test_real_oos_proposed_picks_are_the_settings_scored_on_T():
    oos = O.analyse()
    assert oos["all_selected_json_match"]
    n = 0
    for m in sc.MODELS:
        mres = oos["models"][m]
        assert set(mres["groups"]) == set(O.APPR)
        for a, g in mres["groups"].items():
            p = g["rules"]["R-proposed"]
            assert p is not None and p["scored_on_T"] and p["equals_proposed"], (m, a)
            assert p["T"]["cell"] == "test." + {"edit plain": "edit_plain", "edit + ActReg": "edit_actreg",
                                                 "LoRA plain": "lora_plain", "LoRA + ActReg": "lora_actreg"}[a]
            assert p["T"]["n_T"] == len(O.SEEDS_TEST), (m, a)
            assert all(c["n"] >= O.MIN_SEEDS for c in g["candidates"])
            for r in R.OOS_RULES:
                q = g["rules"][r]
                assert q is not None
                assert q["scored_on_T"] == (q["T"] is not None)
                if r != "R-none" and not q["scored_on_T"]:
                    assert q["adapters"] and all(x.endswith(".pt") for x in q["adapters"])
            n += 1
    assert n == 16
    assert oos["n_picks_scored_on_T"] + oos["n_picks_not_scored_on_T"] == 16 * (len(R.OOS_RULES) - 1)
    assert oos["n_s1b_settings"] == len({(s["model"], s["stem"]) for s in oos["s1b_settings_to_score"]})


@real
def test_real_build_is_deterministic_on_one_model():
    a, ca = RC.build(["sc2_3b"])
    b, cb = RC.build(["sc2_3b"])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert ca == cb
    assert a["summary"]["n_groups_multi"] == 2 and set(a["models"]) == {"sc2_3b"}
    g = a["models"]["sc2_3b"]["groups"]["edit + ActReg"]
    assert g["bootstrap"]["R-proposed"]["B"] == R.B_BOOT
    assert 0 <= g["bootstrap"]["R-proposed"]["share_full_pick"] <= 1


def test_collapse_line_is_strictly_below_half_the_base():
    """A run passing exactly half of the base model's tasks is not collapsed (StarCoder2: 28/36 -> 14/36)."""
    line = D.collapse_line(28 / 36)
    assert not (14 / 36 < line)
    assert 13 / 36 < line
