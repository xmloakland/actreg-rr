"""G1 ClassEval confirmatory design: plan, guards, statistics, cell path and report. CPU only."""
import json
import os

import numpy as np
import pytest

from actreg2 import gap_classeval_confirm as R
from actreg2 import gap_classeval_plan as P
from actreg2 import gap_classeval_stats as ST

HAVE_TREES = os.path.exists(P.RULE_JSON) and os.path.isdir(P.K_TREE) and os.path.isdir(P.C_TREE)
needs_trees = pytest.mark.skipif(not HAVE_TREES, reason="stored run trees not on this machine")


# =========================================================================== plan
@needs_trees
def test_plan_counts_and_read_only_sources():
    units = P.plan()
    assert len(units) == 8 + 48 + 132 + 108
    for u in units:
        if u.adapter:
            assert P._under(u.adapter, P.K_TREE) or P._under(u.adapter, P.C_TREE)
    ks = P.k_settings()
    tier_a = {s["stem"] for s in ks if s["tier"] == "A"}
    for s in ks:
        rules = {pb.split(" / ")[1] for pb in s["picked_by"]}
        assert (s["stem"] in tier_a) == bool(rules & set(P.TIER_A_RULES))
    c = [u for u in units if u.paper == "C"]
    for m in P.MODELS:
        o = sorted(u.info["seed"] for u in c if u.model == m and u.info["corpus"] == "orig")
        f = sorted(u.info["seed"] for u in c if u.model == m and u.info["corpus"] == "facade")
        assert o == f == list(P.C_SEEDS)


@needs_trees
def test_timing_subset_is_six_cells_per_model():
    sub = P.timing_subset(P.plan())
    assert len(sub) == 24
    assert {u.model for u in sub} == set(P.MODELS)


def test_rule_json_hash_is_enforced(tmp_path):
    bad = tmp_path / "rule_compare.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        P.k_settings(str(bad))


def test_family_of():
    assert P.family_of("nx__qwen3b__F1@L25__syn__task__nogate__lam0__lr0.001") == "F1"
    assert P.family_of("nx__qwen7b__F1@L13.19.25__syn__task__nogate__lam0__lr0.001") == "F1x3"
    assert P.family_of("nx__sc2_3b__F2@all__syn__probe__sel__lam3__lr0.0003") == "F2"


# =========================================================================== guards
@pytest.mark.parametrize("path", [os.path.join(P.K.REPO, "runs", "x.json"),
                                  os.path.join(P.K.REPO, "runs_confirm", "a", "b.json"),
                                  os.path.join(P.K.REPO, "runs_s1b", "ledger.jsonl"),
                                  "<root>/actreg_rr_locus/runs_confirm/qwen3b/x.json",
                                  "<root>/actreg3/runs/corpus_test/qwen3b/adapters/x.pt"])
def test_check_write_refuses_stored_trees(path):
    with pytest.raises(SystemExit, match="REFUSING"):
        P.check_write(path)


def test_check_write_allows_study_outputs(tmp_path):
    for p in (os.path.join(P.OUT_ROOT, "heldout", "run.log"), os.path.join(P.REC_ROOT, "smoke", "a.json"),
              str(tmp_path / "x.json")):
        assert P.check_write(p) == p


def test_heldout_refused_without_tag(monkeypatch):
    class Fail:
        returncode, stdout = 1, ""
    monkeypatch.setattr(P, "git", lambda *a: Fail())
    with pytest.raises(SystemExit, match="tag"):
        P.check_heldout_allowed()


def test_heldout_refused_when_frozen_files_changed(monkeypatch):
    class Res:
        def __init__(self, rc):
            self.returncode, self.stdout = rc, "abc"
    monkeypatch.setattr(P, "git", lambda *a: Res(1 if a[0] == "diff" else 0))
    with pytest.raises(SystemExit, match="differ"):
        P.check_heldout_allowed()


# =========================================================================== statistics
def test_boot_arm_unit_weights_equal_point():
    x = np.array([[1, 0, np.nan, 1], [0, 0, 1, 1.0]])
    wt, ws = np.ones((3, 4)), np.ones((3, 2))
    assert np.allclose(ST.boot_arm(x, wt, ws), ST.point(x))
    assert ST.point(x) == pytest.approx((2 / 3 + 0.5) / 2)


def test_k_paired_identical_picks_give_exact_zero():
    rng = np.random.default_rng(1)
    arms = {"a": rng.integers(0, 2, (3, 20)).astype(float), "b": rng.integers(0, 2, (3, 20)).astype(float)}
    r = ST.k_paired([("g1", "a", "a"), ("g2", "b", "b")], arms, b=500)
    assert r["estimate"] == 0 and r["lo"] == 0 and r["hi"] == 0 and r["n_differ"] == 0


def test_k_paired_detects_a_shift():
    rng = np.random.default_rng(2)
    lo_ = (rng.random((3, 40)) < 0.3).astype(float)
    hi_ = (rng.random((3, 40)) < 0.9).astype(float)
    r = ST.k_paired([("g%d" % i, "hi", "lo") for i in range(4)], {"hi": hi_, "lo": lo_}, b=1000)
    assert r["lo"] > 0.3 and r["n_a_better"] == 4 and "groups_resampled" in r
    assert ST.v_superior(r["lo"], r["hi"]) == "held"
    assert ST.k_groups_only(r["per_group"], b=200)["estimate"] == pytest.approx(r["estimate"])


def test_c_pooled_equal_weight_over_models():
    pairs = {"m1": np.full((6, 10), 0.5), "m2": np.zeros((6, 10))}
    r = ST.c_pooled(pairs, b=300)
    assert r["estimate"] == pytest.approx(0.25) and r["lo"] == pytest.approx(0.25)


def test_k_paired_seeds_are_paired_within_group():
    """A seed effect shared by both arms of a group cancels when seeds are paired."""
    seed_eff = np.array([[0.0], [0.5], [1.0]]) * np.ones((3, 30))
    r = ST.k_paired([("g", "a", "b")], {"a": seed_eff * 0.8 + 0.1, "b": seed_eff * 0.8}, b=500)
    assert r["lo"] == pytest.approx(0.1) and r["hi"] == pytest.approx(0.1)


def test_verdict_rules():
    assert ST.v_superior(0.01, 0.2) == "held"
    assert ST.v_superior(-0.2, -0.01) == "not held"
    assert ST.v_superior(-0.1, 0.1) == "not resolved"
    assert ST.v_noninferior(0.0, -0.04, 0.05) == "held"
    assert ST.v_noninferior(-0.06, -0.10, 0.05) == "not held"
    assert ST.v_noninferior(-0.01, -0.08, 0.05) == "not resolved"
    assert ST.v_positive(0.3, 0.1, 0.001) == "held"
    assert ST.v_positive(0.3, 0.1, 0.2) == "not resolved"
    assert ST.v_positive(-0.1, -0.3, 0.5) == "not held"
    assert ST.v_equivalent(0.0, -0.03, 0.04, 0.05) == "held"
    assert ST.v_equivalent(0.1, 0.06, 0.2, 0.05) == "not held"
    assert ST.v_negative([{"estimate": -0.1, "hi": -0.01}, {"estimate": -0.2, "hi": -0.1}]) == "held"
    assert ST.v_negative([{"estimate": 0.01, "hi": 0.1}]) == "not held"
    assert ST.v_below_zero(-0.3, -0.1) == "held"


# =========================================================================== the cell path
def test_cell_generates_scores_and_resumes(tok, model, tmp_path, monkeypatch):
    """Runner.cell + Runner.run on the tiny offline model: records to the record root, one ledger
    line per cell, nothing generated again on a second run."""
    monkeypatch.setattr(R, "GEN", 6)
    monkeypatch.setattr(R, "REC_ROOT", str(tmp_path / "rec"))
    src = "class A:\n    def __init__(self):\n        self.x = 1\n\n    def get(self):\n        return self.x\n"
    tasks = [{"id": "t%d" % i, "kind": "natural", "entry": "A", "source": src, "test": "assert A().get() == 1\n",
              "prim_before": 1.0, "mean_before": 1.0, "size_matched": True} for i in range(3)]
    run = R.Runner.__new__(R.Runner)
    run.split, run.run_name, run.tasks, run.out_dir = "smoke", "smoke", tasks, str(tmp_path / "out")
    run.log = R.Log(str(tmp_path / "out" / "run.log"))
    run.frozen_sha, run.prompts = "x", {"neutral": "# Rewrite\n{code}\n", "directive": "# Split\n{code}\n"}
    run.model_key, run.tok, run.model, run.bs, run.expected, run.ctx = "tiny", tok, model, 2, None, 10 ** 6
    run.pool = R.ThreadPoolExecutor(2)
    run.use = lambda m: None
    units = [P.Unit(1, "base", "tiny", "base", p) for p in P.PROMPTS]
    assert run.run(units, None) == 0
    recs = [json.load(open(R.rec_path("smoke", u), encoding="utf-8")) for u in units]
    assert all(len(r["recs"]) == 3 and r["meta"]["batch_n"] == [2, 1] for r in recs)
    assert {"test_pass", "joint", "parses", "text", "out_tokens", "out_ids", "code_truncated"}         <= set(recs[0]["recs"][0])
    led = open(os.path.join(run.out_dir, "ledger.jsonl"), encoding="utf-8").read().splitlines()
    assert len(led) == 2 and "text" not in led[0]
    assert run.run(units, None) == 0
    assert len(open(os.path.join(run.out_dir, "ledger.jsonl"), encoding="utf-8").read().splitlines()) == 2


def test_estimate_bounds(tmp_path):
    led = tmp_path / "ledger.jsonl"
    led.write_text(json.dumps({"split": "smoke", "model": "qwen3b", "family": "F1", "n": 8, "bs": 12,
                               "batch_sec": [80.0], "batch_n": [8]}) + "\n", encoding="utf-8")
    u = [P.Unit(3, "K", "qwen3b", "a", "neutral", "x.pt", "F1")]
    e = R.estimate(u, str(led), n_tasks=41, load_sec=0)
    assert e["lower"]["gpu_hours"] < e["upper"]["gpu_hours"]


# =========================================================================== report
@needs_trees
def test_trimmed_scope_matches_the_six_differing_groups():
    kd = P.k_differing()
    assert len(kd) == 6
    units = P.scoped(P.plan())
    k = [u for u in units if u.paper == "K"]
    assert len(k) == 18 and all(u.prompt == "neutral" and u.model == "qwen3b" for u in k)
    assert {(u.model, u.info["stem"]) for u in k} == {(m, s) for m, a, b in kd.values() if m == "qwen3b"
                                                      for s in (a, b)}
    assert len(units) == 31
    assert len([u for u in units if u.paper == "C"]) == 12
    assert [(u.model, u.prompt) for u in units if u.paper == "base"] == list(P.SCOPE_BASE)


@needs_trees
def test_report_on_synthetic_records(tmp_path):
    """Synthetic outcomes with a known answer: lowest safe lr passes everything, the objective's
    pick half; public-first passes, original order fails on an entry-class NameError."""
    from actreg2 import gap_classeval_report as REP
    kd = P.k_differing()
    low = {s for _, s, _ in kd.values()}
    ids = ["t%d" % i for i in range(1, 9)]

    def rec(t, ok):
        err = "" if ok else "NameError: name 'A' is not defined"
        return {"id": t, "kind": "natural", "entry": "A", "size_matched": False, "test_pass": ok,
                "joint": False, "parses": True, "gen": "class B: pass", "text": "class B: pass",
                "test_err": err, "hit_max_new": False}
    for u in P.scoped(P.plan()):
        if u.paper == "base":
            oks = [True] * 8
        elif u.paper == "C":
            oks = [u.info["corpus"] == "facade"] * 8
        else:
            oks = [True] * 8 if u.info["stem"] in low else [True, False] * 4
        d = tmp_path / "syn" / u.model
        d.mkdir(parents=True, exist_ok=True)
        (d / ("%s__%s.json" % (u.arm, u.prompt))).write_text(json.dumps(
            {"meta": {"key": u.key, "model": u.model, "arm": u.arm, "prompt": u.prompt, "paper": u.paper},
             "recs": [rec(t, ok) for t, ok in zip(ids, oks)]}), encoding="utf-8")
    res = REP.analyse("syn", root=str(tmp_path))
    g1 = res["K"]["K-G1"]
    assert g1["verdict"] == "held" and g1["contrast"]["estimate"] == pytest.approx(3 * 0.5 / 4)
    assert res["K"]["K-G1-NI"]["verdict"] == "held"
    assert g1["contrast"]["n_differ"] == 3 and g1["contrast"]["n_groups"] == 4
    assert res["K"]["K-G2"]["verdict"].startswith("out of scope")
    assert res["K"]["K-G3"]["verdict"] in ("held", "not held")
    c = res["C"]
    assert c["C-G1"]["verdict"] == "held" and c["pooled_hier"]["estimate"] == pytest.approx(1.0)
    assert c["C-G2"]["verdict"] == "held" and c["C-G3"]["verdict"] == "held"
    assert "K-G1" in REP.markdown(res)


def test_generate_with_ids_matches_the_harness(tok, model):
    from actreg2.modeling import generate_batch
    prompts = ["class A:\n    pass\n", "# x\nclass Bee:\n    def f(self):\n        return 1\n"]
    texts, ids = R.generate_with_ids(tok, model, prompts, 7, None)
    assert texts == generate_batch(tok, model, prompts, 7)
    assert all(len(r) <= 7 for r in ids)
    assert [tok.decode(r, skip_special_tokens=True) for r in ids] == texts
