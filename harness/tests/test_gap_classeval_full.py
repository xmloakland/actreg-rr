"""G1 extension (ADDENDUM_full.md): kfull scope, its tag guard, the runner's gate and the analysis. CPU only."""
import json
import os

import numpy as np
import pytest

from actreg2 import gap_classeval_confirm as R
from actreg2 import gap_classeval_full as F
from actreg2 import gap_classeval_plan as P
from actreg2 import gap_classeval_stats as ST

HAVE_TREES = os.path.exists(P.RULE_JSON) and os.path.isdir(P.K_TREE) and os.path.isdir(P.C_TREE)
needs_trees = pytest.mark.skipif(not HAVE_TREES, reason="stored run trees not on this machine")


@needs_trees
def test_kfull_scope_cells_and_order():
    units = F.kfull(P.plan())
    assert len(units) == 46 and len({u.key for u in units}) == 46
    assert all(u.prompt == "neutral" and u.paper in ("base", "K") for u in units)
    stored = [u for u in P.scoped(P.plan()) if u.paper != "C"]
    assert [u.key for u in units[:19]] == [u.key for u in stored]
    new = units[19:]
    kd = P.k_differing()
    g1 = {(m, s) for m, a, b in kd.values() if m != "qwen3b" for s in (a, b)}
    assert len(g1) == 6
    first = new[:18]                                   # K-G1's new groups come first
    assert all(u.paper == "K" and (u.model, u.info["stem"]) in g1 for u in first)
    assert {(u.model, u.info["stem"]) for u in first} == g1
    assert sorted(u.info["seed"] for u in first if u.info["stem"] == first[0].info["stem"]) == [400, 401, 402]
    rest = new[18:]
    assert sorted(u.model for u in rest if u.paper == "base") == ["granite3b", "qwen7b", "sc2_3b"]
    g3 = F.g3_picks()
    assert set(g3) == set(P.MODELS)
    assert {(u.model, u.info["stem"]) for u in rest if u.paper == "K"} == {
        (m, s) for m, s in g3.items() if m in ("qwen7b", "granite3b")}
    assert ("sc2_3b", g3["sc2_3b"]) in g1                       # StarCoder2's K-G3 pick is a K-G1 arm
    assert all(P._under(u.adapter, P.K_TREE) for u in units if u.adapter)


@needs_trees
def test_groups_all_has_sixteen_with_six_differing():
    gs = F.groups_all()
    assert len(gs) == 16
    assert sum(g["picks"][F.LS] != g["picks"][F.PR] for g in gs) == 6


def test_full_refused_without_tag(monkeypatch):
    class Fail:
        returncode, stdout = 1, ""
    monkeypatch.setattr(F, "git", lambda *a: Fail())
    with pytest.raises(SystemExit, match="tag"):
        F.check_full_allowed()


def test_full_refused_when_frozen_files_changed(monkeypatch):
    class Res:
        def __init__(self, rc):
            self.returncode, self.stdout = rc, "abc"
    monkeypatch.setattr(F, "git", lambda *a: Res(1 if a[0] == "diff" else 0))
    with pytest.raises(SystemExit, match="differ"):
        F.check_full_allowed()


def test_full_freezes_the_old_files_and_the_addendum():
    assert set(P.FROZEN_FILES) < set(F.FULL_FROZEN)
    assert "runs_gap/classeval/ADDENDUM_full.md" in F.FULL_FROZEN
    assert F.LOG_NAME != "run.log" and F.LEDGER_NAME != "ledger.jsonl"


@needs_trees
def test_runner_still_refuses_scope_full_on_heldout():
    with pytest.raises(SystemExit, match="REFUSING"):
        R.main(["--split", "heldout", "--scope", "full"])


@needs_trees
def test_runner_kfull_on_heldout_goes_through_the_new_tag(monkeypatch):
    called = []

    def stop():
        called.append(1)
        raise SystemExit("REFUSING: stub")
    monkeypatch.setattr(F, "check_full_allowed", stop)
    monkeypatch.setattr(R, "check_heldout_allowed", lambda: pytest.fail("old tag used for kfull"))
    with pytest.raises(SystemExit, match="stub"):
        R.main(["--split", "heldout", "--scope", "kfull"])
    assert called


def test_estimand_ii_is_i_scaled_in_every_draw():
    """Groups fixed, the same draws: (ii) over 16 groups = (i) over the 6 differing x 6/16."""
    rng = np.random.default_rng(3)
    arms = {s: (rng.random((3, 30)) < p).astype(float) for s, p in
            (("a1", .6), ("b1", .4), ("a2", .5), ("b2", .5), ("a3", .7), ("b3", .2))}
    diff = [("g1", "a1", "b1"), ("g2", "a2", "b2"), ("g3", "a3", "b3")]
    same = [("z%d" % i, "a1", "a1") for i in range(5)]
    r6, r16 = ST.k_paired(diff, arms, b=400), ST.k_paired(diff + same, arms, b=400)
    f = 3 / 8
    assert r16["estimate"] == pytest.approx(r6["estimate"] * f)
    assert r16["lo"] == pytest.approx(r6["lo"] * f) and r16["hi"] == pytest.approx(r6["hi"] * f)
    assert ST.v_superior(r16["lo"], r16["hi"]) == ST.v_superior(r6["lo"], r6["hi"])


@needs_trees
def test_analyse_full_on_synthetic_records(tmp_path, monkeypatch):
    """Lowest safe lr passes everything, the objective's pick half the tasks; bases pass half,
    so every K-G3 pick is unsafe only where it passes half (Qwen-3B, Qwen-7B, Granite) ... here
    the objective's edit + ActReg picks pass half against a base of 1/2: safe."""
    from actreg2 import gap_classeval_report as REP
    kd = P.k_differing()
    low = {(m, s) for m, s, _ in kd.values()}
    ids = ["t%d" % i for i in range(1, 9)]

    def rec(t, ok):
        return {"id": t, "kind": "natural" if t < "t5" else "merged", "entry": "A", "size_matched": False,
                "test_pass": ok, "joint": False, "parses": True, "gen": "class A: pass", "text": "class A: pass",
                "test_err": "", "hit_max_new": False, "code_truncated": False}
    d = tmp_path / "syn"
    for u in F.kfull(P.plan()):
        if u.paper == "base":
            oks = [True, False] * 4
        else:
            oks = [True] * 8 if (u.model, u.info["stem"]) in low else [True, False] * 4
        (d / u.model).mkdir(parents=True, exist_ok=True)
        (d / u.model / ("%s__%s.json" % (u.arm, u.prompt))).write_text(json.dumps(
            {"meta": {"key": u.key, "model": u.model, "arm": u.arm, "prompt": u.prompt, "paper": u.paper},
             "recs": [rec(t, ok) for t, ok in zip(ids, oks)]}), encoding="utf-8")
    res = F.analyse_full(REP.load_records("syn", root=str(tmp_path)))
    g1 = res["K-G1"]
    assert g1["i_6_differing"]["estimate"] == pytest.approx(0.5)
    assert g1["ii_16_groups"]["estimate"] == pytest.approx(0.5 * 6 / 16)
    assert g1["verdict"] == g1["verdict_i"] == "held" and g1["K-G1-NI"] == "held"
    assert set(g1["per_model"]) == {"qwen3b", "sc2_3b", "qwen7b"}
    assert res["frozen_K-G1_qwen3b_4_groups"]["estimate"] == pytest.approx(3 * 0.5 / 4)
    g3 = res["K-G3"]
    assert g3["n_models"] == 4
    exp_safe = all(v["arm_pass"] >= 0.5 - 0.05 for v in g3["per_model"].values())
    assert g3["verdict"] == ("held" if exp_safe else "not held")
    assert "K-G1 (ii)" in F.markdown(res)


def test_write_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "OUT_ROOT", str(tmp_path))
    (tmp_path / "heldout").mkdir()
    (tmp_path / "heldout" / "report_full.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="never overwritten"):
        F._write("report_full", {})


def test_new_code_files_under_500_lines():
    here = os.path.dirname(os.path.dirname(os.path.abspath(F.__file__)))
    for f in ("actreg2/gap_classeval_full.py", "actreg2/gap_classeval_confirm.py", "tests/test_gap_classeval_full.py"):
        with open(os.path.join(here, f), encoding="utf-8") as fh:
            assert sum(1 for _ in fh) <= 500
