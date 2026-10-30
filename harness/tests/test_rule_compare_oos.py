"""CPU tests for the out-of-sample mode of rule_compare.py with the S1b tree (rule_compare_oos,
rule_compare_oos_table).

Synthetic cases fix the aggregation (one function for both sources), the regret against the
best scored candidate and the determinism of the pooled bootstrap; the real-data cases (read-only
on the confirmatory and S1b trees) check that the 144 S1b cells of 24 settings are read, that
the merged 16 x 7 outcome table has no missing cell, that every outcome carries its source and
n, that score_s1b.py still plans the same 144 cells from the JSON, and that a second run is
byte-identical.

Run: cd D:/actreg_rr && C:/Users/yangx/miniconda3/envs/actreg2/python.exe -m pytest -q harness/tests/test_rule_compare_oos.py
"""
import json
import os
import sys

import numpy as np
import pytest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HARNESS, "analysis"))
sys.path.insert(0, HARNESS)

import rule_compare as RC  # noqa: E402
import rule_compare_data as D  # noqa: E402
import rule_compare_oos as O  # noqa: E402
import rule_compare_oos_table as OT  # noqa: E402
import rule_compare_rules as R  # noqa: E402
import select_config as sc  # noqa: E402

HAVE = os.path.isdir(os.path.join(O.CONFIRM_TREE, "qwen3b", "cells")) and \
    os.path.isdir(os.path.join(O.S1B_TREE, "qwen3b", "cells"))
real = pytest.mark.skipif(not HAVE, reason="confirmatory or S1b tree not on this machine")
S1B_CELLS = {"qwen3b": 36, "sc2_3b": 42, "granite3b": 36, "qwen7b": 30}
S1B_SETTINGS = {"qwen3b": 6, "sc2_3b": 7, "granite3b": 6, "qwen7b": 5}
TABLE_RULES = ["R-proposed", "R-rewrite", "R-safety", "R-usefulness", "R-lowlr", "R-lowlr-safe", "R-loss"]


# ----------------------------------------------------------------------------- synthetic
def _recs(p: float, j: float, n: int = 36) -> list:
    return [(1.0 if i < round(p * n) else 0.0, 1.0 if i < round(j * n) else 0.0, 0.5, "g%d" % i) for i in range(n)]


def _test_dict(source: str, seeds: list, p: float, j: float) -> dict:
    return {"cell": "test.x" if source == "confirm" else "s1b", "source": source,
            "seeds": {s: {"neutral": _recs(p, j), "directive": _recs(p, j)} for s in seeds}}


def test_toy_t_summary_aggregates_both_sources_the_same_way():
    base_t = [(1.0, 0.0, None, "b%d" % i) for i in range(36)]
    a = O.t_summary(_test_dict("confirm", list(range(500, 520)), .5, .25), base_t)
    b = O.t_summary(_test_dict("s1b", [400, 401, 402], .5, .25), base_t)
    assert (a["source"], a["n_T"], a["seeds"]) == ("confirm", 20, list(range(500, 520)))
    assert (b["source"], b["n_T"], b["seeds"]) == ("s1b", 3, [400, 401, 402])
    assert a["T_neutral"] == pytest.approx(b["T_neutral"]) == pytest.approx(.5)
    assert a["T_directive"] == pytest.approx(b["T_directive"]) == pytest.approx(.25)
    # a seed with one prompt missing is left out of the mean and of the seed list
    t = _test_dict("s1b", [400, 401, 402], .5, .25)
    del t["seeds"][401]["directive"]
    c = O.t_summary(t, base_t)
    assert c["n_T"] == 2 and c["seeds"] == [400, 402]


def _cand(lam, lr, v_pass, v_joint, T, T_s1b=None):
    return {"key": ["m", "edit@probe", "probe", "sel", lam, lr], "stem": "nx__m__lam%g__lr%g" % (lam, lr),
            "lam": lam, "lr": lr, "three": False, "layers": "25", "n": 3, "V_neutral": v_pass,
            "V_directive": v_joint, "V_unchanged": 0.0, "loss": 1.0, "adapters": ["a.pt"], "T": T,
            "T_s1b": T_s1b if T_s1b is not None else (T if T and T["source"] == "s1b" else None)}


def _t(source, p, j):
    return {"cell": "x", "source": source, "seeds": [1], "n_T": 20 if source == "confirm" else 3, "T_neutral": p,
            "T_directive": j, "collapsed": 0.0, "unchanged": 0.0, "lcom4": 1.0, "n_passing_scored": 1,
            "n_passing_unscored": 0}


def _toy_group(a_s1b=None):
    """Base V pass 0.80, T pass 0.80. A (the proposed pick, confirm source) is T-safe; B (S1b
    source) is unsafe on T (0.70 < 0.75) with the higher joint-win; C has no outcome. Best scored
    pass = A's 0.85; best T-safe joint = A's 0.50. a_s1b: A's own selection-stage outcome (S1c)."""
    A = _cand(1.0, 1e-3, .85, .60, _t("confirm", .85, .50), a_s1b)
    B = _cand(3.0, 1e-4, .80, .70, _t("s1b", .70, .90))
    C = _cand(10.0, 3e-4, .78, .65, None)
    prop = O.pick_record(A, A)
    rules = {"R-proposed": prop, "R-rewrite": prop, "R-safety": prop, "R-usefulness": O.pick_record(B, A),
             "R-lowlr": O.pick_record(B, A), "R-lowlr-safe": O.pick_record(B, A), "R-loss": O.pick_record(C, A),
             "R-none": None}
    g = {"escalated": False, "n_candidates": 3, "n_safe_V": 3, "candidates": [A, B, C], "rules": rules,
         "inherited": {"spec": None, "in_candidates": False, "pick": None}}
    return g


def test_toy_group_outcomes_regret_against_the_best_scored_candidate():
    o = OT.group_outcomes(_toy_group(), .80, .80)
    assert (o["n_scored"], o["n_T_safe_scored"], o["oracle_joint_flagged"]) == (2, 1, False)
    assert o["oracle_pass_scored"] == .85 and o["oracle_joint_scored"] == .50     # B unsafe on T: excluded
    p, u, l = o["rules"]["R-proposed"], o["rules"]["R-usefulness"], o["rules"]["R-loss"]
    assert (p["source"], p["n_T"], p["regret_pass"], p["regret_joint"], p["unsafe_T"]) == ("confirm", 20, 0.0, 0.0, False)
    assert (u["source"], u["n_T"], u["unsafe_T"]) == ("s1b", 3, True)
    assert u["regret_pass"] == pytest.approx(.15) and u["regret_joint"] == pytest.approx(-.40)
    assert l is None and o["rules"]["R-inherited"] is None
    # no T-safe scored candidate: the joint oracle falls back to all scored and is flagged
    o2 = OT.group_outcomes(_toy_group(), .80, .95)
    assert o2["oracle_joint_flagged"] and o2["oracle_joint_scored"] == .90


def test_toy_pool_and_paired_are_deterministic_and_consistent():
    cs = [("m", "g%d" % i, OT.group_outcomes(_toy_group(), .80, .80)) for i in range(3)]
    for c in cs:
        c[2]["rules"]["R-loss"] = dict(c[2]["rules"]["R-usefulness"])
    a, b = OT.pool(cs, np.random.default_rng(0)), OT.pool(cs, np.random.default_rng(0))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    v = a["R-usefulness"]
    assert v["n_groups"] == 3 and v["n_from_s1b"] == 3 and v["unsafe_T"] == 3 and v["n_equals_proposed"] == 0
    assert v["regret_pass_ci"][0] <= v["mean_regret_pass"] <= v["regret_pass_ci"][1]
    assert a["R-inherited"] is None
    pr = OT.paired(cs, np.random.default_rng(0))
    assert pr["R-usefulness"]["mean_delta_T_neutral"] == pytest.approx(a["R-proposed"]["mean_T_neutral"] - v["mean_T_neutral"])
    assert pr["R-usefulness"]["n_differ"] == 3 and pr["R-usefulness"]["differ_proposed_better_T_pass"] == 3
    assert pr["R-usefulness"]["n_differ_cross_source"] == 3
    assert pr["R-rewrite"]["n_differ"] == 0 and pr["R-rewrite"]["mean_delta_regret_pass"] == 0.0


def _toy_oos(a_s1b, c_s1b=None):
    """a_s1b: the proposed pick's own selection-stage outcome (S1c); c_s1b: candidate C's (the
    lowest-loss pick), so that the variant can be complete."""
    g = _toy_group(a_s1b)
    if c_s1b is not None:                       # as the loader does: T falls back to the S1b outcome
        for rec in (g["candidates"][2], g["rules"]["R-loss"]):
            rec["T_s1b"], rec["T"] = c_s1b, c_s1b
        g["rules"]["R-loss"].update({"scored_on_T": True, "T_source": "s1b"})
    return {"models": {"m": {"base": {"V_pass": .80, "T_pass": .80}, "groups": {"edit plain": g}}}}


def test_toy_same_source_variant_uses_the_s1b_outcome_for_every_rule():
    # both sources present for the proposed pick A: the variant takes A's S1b outcome for every rule;
    # scored on S1b: A .80/.45, B .70/.90 (unsafe on T), C .75/.55 -> best pass A, best T-safe joint C
    both = _toy_oos(_t("s1b", .80, .45), _t("s1b", .75, .55))
    ss = OT.same_source(both)
    assert ss["complete"] and ss["n_proposed_missing"] == 0 and ss["n_missing"] == 0
    o = ss["pooled"]
    assert o["R-proposed"]["n_from_s1b"] == 1 and o["R-proposed"]["mean_T_neutral"] == .80
    assert o["R-usefulness"]["n_from_s1b"] == 1 and o["R-usefulness"]["mean_T_neutral"] == .70
    assert o["R-proposed"]["mean_regret_pass"] == pytest.approx(.0) and o["R-proposed"]["mean_regret_joint"] == pytest.approx(.10)
    assert o["R-usefulness"]["mean_regret_pass"] == pytest.approx(.10) and o["R-loss"]["mean_regret_joint"] == pytest.approx(.0)
    assert ss["paired_vs_proposed"]["R-usefulness"]["mean_delta_T_neutral"] == pytest.approx(.10)
    assert ss["claims"] is not None
    # the mixed table still reads A's confirm outcome (and C's S1b one as its only outcome)
    mixed = OT.analyse(both)
    assert mixed["pooled"]["R-proposed"]["n_from_confirm"] == 1 and mixed["pooled"]["R-proposed"]["mean_T_neutral"] == .85
    assert mixed["pooled"]["R-loss"]["n_from_s1b"] == 1
    # S1c not scored yet: the variant reports the gap instead of failing
    ss2 = OT.same_source(_toy_oos(None))
    assert not ss2["complete"] and ss2["n_proposed_missing"] == 1 and ss2["claims"] is None
    assert ss2["pooled"]["R-proposed"] is None and ss2["pooled"]["R-usefulness"]["n_groups"] == 1
    assert ss2["paired_vs_proposed"]["R-usefulness"] is None
    assert "m / edit plain / R-proposed" in ss2["missing"] and "m / edit plain / R-loss" in ss2["missing"]


def test_toy_write_tex_same_writes_the_same_source_rows_and_status(tmp_path):
    rule_tex = {r: r for r in OT.ROWS}
    c = "% c" + chr(10)
    ot = OT.analyse(_toy_oos(_t("s1b", .80, .45), _t("s1b", .75, .55)))
    OT.write_tex_same(ot, str(tmp_path / "same.tex"), c, rule_tex)
    tex = (tmp_path / "same.tex").read_text(encoding="utf-8")
    assert "SAME SOURCE" in tex and "Status: complete" in tex
    assert "R-proposed & 1 & 0.80 $[0.80, 0.80]$" in tex and "R-inherited & 0 & --" in tex
    assert tex.rstrip().endswith(chr(92) + "bottomrule") and tex.count(chr(92) * 2 + chr(10)) == len(OT.ROWS)
    ot2 = {"same_source": OT.same_source(_toy_oos(None)), "B": OT.B_OOS, "seed": OT.SEED}   # S1c not scored yet
    OT.write_tex_same(ot2, str(tmp_path / "same2.tex"), c, rule_tex)
    tex2 = (tmp_path / "same2.tex").read_text(encoding="utf-8")
    assert "INCOMPLETE until S1c" in tex2 and "R-proposed & 0 & --" in tex2
    OT.write_tex(ot, str(tmp_path / "mixed.tex"), c, rule_tex)
    assert "R-proposed & 1 (1 / 0) & 0.85" in (tmp_path / "mixed.tex").read_text(encoding="utf-8")

# ----------------------------------------------------------------------------- real data
@pytest.fixture(scope="module")
def oos():
    return O.analyse()


@real
def test_real_s1b_cells_are_read_144_cells_24_settings():
    total, settings, all_cells = 0, 0, 0
    for m in sc.MODELS:
        _, _, test, s1b, n = O.read_tree(m)
        assert n["tag_s1b"] == S1B_CELLS[m] and n["s1b"] == n["tag_s1b"] + n.get("tag_s1c", 0), (m, n)
        s1b = {s: t for s, t in s1b.items() if t["cell"] == "s1b"}        # the S1b cells (S1c may be added later)
        assert len(s1b) == S1B_SETTINGS[m] and not set(s1b) & set(test), m
        all_cells += n["s1b"]                                                    # S1b and S1c cells together
        n = {**n, "s1b": sum(len(pr) for t in s1b.values() for pr in t["seeds"].values()), "s1b_settings": len(s1b)}
        assert n["s1b"] == S1B_CELLS[m]
        for stem, t in s1b.items():
            assert sorted(t["seeds"]) == O.SEEDS_S1B and all(set(pr) == {"neutral", "directive"} for pr in t["seeds"].values()), stem
            assert all(len(recs) == 36 for pr in t["seeds"].values() for recs in pr.values())
        total, settings = total + n["s1b"], settings + n["s1b_settings"]
    assert (total, settings) == (144, 24)
    with open(os.path.join(O.S1B_TREE, "ledger.jsonl"), encoding="utf-8") as fh:
        assert sum(1 for line in fh if line.strip()) == all_cells == 240        # one ledger line per cell: 144 S1b + 96 S1c


@real
def test_real_merged_outcome_table_has_no_missing_cell(oos):
    assert oos["n_picks_scored_on_T"] == 112 and oos["n_picks_not_scored_on_T"] == 0
    assert oos["n_picks_scored_by_source"] == {"confirm": 70, "s1b": 42}
    assert oos["n_s1b_settings"] == 24 == oos["n_s1b_settings_scored"] and oos["s1b_cells"] == S1B_CELLS
    assert oos["s1c_cells"] == {m: 24 for m in S1B_CELLS}                     # S1c: 4 proposed picks x 6 cells per model, complete
    assert all(s["s1b_scored"] and s["n_T"] == 3 for s in oos["s1b_settings_to_score"])
    ot = oos["outcomes"]
    assert ot["n_missing"] == 0 and ot["missing"] == [] and ot["n_groups"] == 16 and OT.RULES == TABLE_RULES
    for name, o in ot["groups"].items():
        for r in TABLE_RULES:
            x = o["rules"][r]
            assert x is not None, (name, r)
            assert x["source"] in ("confirm", "s1b") and x["n_T"] == (20 if x["source"] == "confirm" else 3), (name, r)
            assert x["regret_pass"] >= -D.TOL and x["regret_pass"] == pytest.approx(o["oracle_pass_scored"] - x["T_neutral"])
            if not x["unsafe_T"]:
                assert x["regret_joint"] >= -D.TOL, (name, r)
        p = o["rules"]["R-proposed"]
        assert p["source"] == "confirm" and p["seeds"] == O.SEEDS_TEST and p["equals_proposed"]
        assert o["n_scored"] >= 1 and o["n_scored"] <= o["n_candidates"]
    for m, mres in oos["models"].items():
        for a, g in mres["groups"].items():
            for c in g["candidates"]:
                if c["T"] and c["T"]["source"] == "s1b":
                    assert c["T"]["seeds"] == O.SEEDS_S1B and c["T"]["cell"] == "s1b", (m, a)
    pooled = ot["pooled"]
    for r in TABLE_RULES:
        v = pooled[r]
        assert v["n_groups"] == 16 and v["n_from_confirm"] + v["n_from_s1b"] == 16
        assert v["regret_pass_ci"][0] <= v["mean_regret_pass"] <= v["regret_pass_ci"][1]
    assert pooled["R-proposed"]["n_from_confirm"] == 16 and pooled["R-rewrite"]["n_equals_proposed"] == 16
    assert set(ot["per_model"]) == set(sc.MODELS) and all(ot["per_model"][m]["R-proposed"]["n_groups"] == 4 for m in sc.MODELS)
    ls = ot["paired_vs_proposed"]["R-lowlr-safe"]
    assert ls["n_differ"] == 6 == ls["n_differ_cross_source"]      # every differing pick is an S1b outcome
    assert ot["source_gap"]["confirm"]["n_settings"] + ot["source_gap"]["s1b"]["n_settings"] >= 24 + 16
    # same-source variant: consistent with the candidates' T_s1b, never failing while S1c is unscored
    ss = ot["same_source"]
    want = sum(oos["models"][m]["groups"][a]["rules"]["R-proposed"]["T_s1b"] is None
               for m in oos["models"] for a in oos["models"][m]["groups"])
    assert ss["n_proposed_missing"] == want and ss["complete"] == (ss["n_missing"] == 0)
    for r in TABLE_RULES:
        v = ss["pooled"][r]
        assert v is None or v["n_from_confirm"] == 0


@real
def test_real_score_s1b_proposed_mode_plans_96_cells(oos):
    import score_s1b as S
    path = os.path.join(HARNESS, "analysis", "rule_compare.json")
    prop = S.load_settings(path, which="proposed")
    cells = S.plan(prop)
    assert len(prop) == 16 and len(cells) == 96 and S.TAG["proposed"] == "s1c"
    assert all(c["key"].startswith("cfT__") and c["seed"] in O.SEEDS_S1B for c in cells)
    alt = {(s["model"], s["stem"]) for s in S.load_settings(path)}
    assert not alt & {(s["model"], s["stem"]) for s in prop} and len(alt) == 24
    with pytest.raises(SystemExit):
        S.load_settings(path, which="other")


@real
def test_real_oos_analysis_is_byte_identical_on_a_second_run(oos):
    again = O.analyse()
    assert json.dumps(oos, sort_keys=True) == json.dumps(again, sort_keys=True)


@real
def test_real_score_s1b_plans_the_same_144_cells_from_the_json():
    import score_s1b as S
    path = os.path.join(HARNESS, "analysis", "rule_compare.json")
    cells = S.plan(S.load_settings(path))
    assert len(cells) == 144 and len({(c["model"], c["stem"]) for c in cells}) == 24
    assert all(os.path.exists(os.path.join(O.S1B_TREE, c["model"], "cells", c["key"] + ".json")) for c in cells)
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    assert d["design"]["trees"]["s1b"] == O.S1B_TREE
    assert d["confirm_oos"]["outcomes"]["n_missing"] == 0
    assert set(d["summary"]["rules"]) == set(R.RULES)                 # in-sample keys still present


@real
def test_real_same_source_variant_is_complete_and_pins_the_headline(oos):
    """The paper's headline (same-source pooled means, 2026-10-30) comes from a complete same-source table."""
    s = oos["outcomes"]["same_source"]
    assert s["complete"] and s["n_missing"] == 0 and s["n_proposed_missing"] == 0
    p = s["pooled"]
    assert round(p["R-proposed"]["mean_T_neutral"], 3) == 0.587
    assert round(p["R-lowlr-safe"]["mean_T_neutral"], 3) == 0.622
    assert p["R-proposed"]["n_groups"] == p["R-lowlr-safe"]["n_groups"] == 16
