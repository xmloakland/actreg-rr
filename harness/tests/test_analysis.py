"""The confirmatory analysis on simulated cells with known effects."""
import json
import os

import numpy as np
import pytest

from actreg2 import analysis as A
from actreg2 import config as K
from actreg2 import design as D
from actreg2 import store as S

N = 48


def _frozen():
    return {"n_confirm": N, "taus": {"qwen3b": {"sel": 0.0, "sat": 1.0}},
            "F2": {"lambda": 1.0, "lr": 3e-4}, "rq3": {}}


def _write(fz, model, arm, prompt, pass_rate, joint, mean_red=0.1, smoke=False):
    ev = D.Eval(model, arm, prompt)
    a = A.parse_arm(arm) if arm not in ("base", "incontext") else None
    gmeta = {}
    if a and a["gate"]:
        gmeta = {"adapter_achieved_gate": K.GATE_TARGETS[a["gate"]],
                 "adapter_tau": fz["taus"]["qwen3b"][a["gate"]]}
    S.write_json(S.cell_path(ev), {
        "meta": {"job": ev.__dict__, "smoke": smoke, "frozen_sha": S.sha(fz), **gmeta},
        "summary": {"n": 66, "pass": float(pass_rate), "joint": float(joint),
                    "parses": 1.0, "mean_red": float(mean_red)}, "recs": []})


def simulate(tmp_path, monkeypatch, *, f2_anchor=0.35, did=0.35, f2_task_dir=0.68,
             f2_task_neutral=0.25, seed=0, n=N):
    monkeypatch.setattr(K, "OUT", str(tmp_path / "runs"))
    rng = np.random.default_rng(seed)
    fz = _frozen()
    m = "qwen3b"
    _write(fz, m, "base", "neutral", 0.77, 0.0, 0.01)
    _write(fz, m, "base", "directive", 0.53, 0.53)
    led = []
    for f in ("F1", "F2"):
        lam, lr = (3.0, 1e-3) if f == "F1" else (1.0, 3e-4)
        for s in range(100, 100 + n):
            e = lambda sd=0.12: rng.normal(0, sd)
            task_n = (0.23 if f == "F1" else f2_task_neutral) + e()
            anc = 0.50 if f == "F1" else f2_anchor
            p_sel = task_n + anc + e(0.1)
            p_sat = p_sel - did / 2 + e(0.1)
            h_sel = p_sel - 0.15 + e(0.1)
            h_sat = h_sel + did / 2 + e(0.1)
            vals = {("task", None, "neutral"): (task_n, 0.07),
                    ("task", None, "directive"): (0.68, (0.68 if f == "F1" else f2_task_dir) + e(0.08)),
                    ("probe", "sel", "neutral"): (p_sel, 0.15), ("probe", "sel", "directive"): (0.68, 0.65 + e(0.08)),
                    ("probe", "sat", "neutral"): (p_sat, 0.1), ("sham", "sel", "neutral"): (h_sel, 0.03),
                    ("sham", "sat", "neutral"): (h_sat, 0.03)}
            for (obj, g, pr), (pa, jo) in vals.items():
                t = D.Train(m, f, obj, g, 0.0 if obj == "task" else lam, lr, s)
                _write(fz, m, t.key, pr, np.clip(pa, 0, 1), np.clip(jo, 0, 1))
            led.append({"kind": "distinct", "model": m, "family": f, "seed": s, "min_diff": 1.0})
    os.makedirs(K.OUT, exist_ok=True)
    with open(os.path.join(K.OUT, "ledger.jsonl"), "w") as fh:
        fh.write("\n".join(json.dumps(r) for r in led) + "\n")
    scores = np.random.default_rng(1).normal(3, 1, 90)
    from actreg2 import gate as G
    fz["taus"]["qwen3b"] = {k: G.tau_for_target(scores, t) for k, t in K.GATE_TARGETS.items()}
    S.write_json(os.path.join(S.mdir(m, ""), "taus.json"), {"scores": scores.tolist()})
    # frozen changed (taus) -> rewrite cells' SHA and the adapter tau they record
    for fn in os.listdir(S.mdir(m, "cells")):
        p = os.path.join(S.mdir(m, "cells"), fn)
        c = S.read_json(p)
        c["meta"]["frozen_sha"] = S.sha(fz)
        a = A.parse_arm(c["meta"]["job"]["arm"]) if c["meta"]["job"]["arm"] not in ("base", "incontext") else None
        if a and a["gate"]:
            c["meta"]["adapter_tau"] = fz["taus"]["qwen3b"][a["gate"]]
        S.write_json(p, c)
    return fz


def test_all_effects_present(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch)
    r = A.analyze(fz)
    assert all(v["ok"] for v in r["checks"].values()), r["checks"]
    st = {h: v["status"] for h, v in r["hypotheses"].items()}
    assert st == {h: "supported" for h in ("H1", "H2", "H3", "H4", "H5")}, st
    assert r["reading"].startswith("The directive gain comes from the training data")
    assert r["hypotheses"]["H1"]["mean"] == pytest.approx(0.35, abs=0.05)
    md = A.to_markdown(r)
    assert "Pre-registered reading" in md


def test_anchor_absent_in_f2(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch, f2_anchor=0.0)
    r = A.analyze(fz)
    assert r["hypotheses"]["H1"]["status"] == "not supported"
    assert r["hypotheses"]["H4"]["status"] == "not supported"      # 0.5 vs 0.0 is not equivalent
    assert r["reading"].startswith("The directive gain is architecture-free")


def test_no_collapse_in_f2_makes_h1_h4_not_applicable(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch, f2_task_neutral=0.75, f2_anchor=0.0)
    r = A.analyze(fz)
    assert not r["checks"]["2_f2_collapse_exists"]["ok"]
    assert r["hypotheses"]["H1"]["status"].startswith("not applicable")
    assert r["hypotheses"]["H4"]["status"].startswith("not applicable")
    assert r["hypotheses"]["H1"]["holm_threshold"] <= 0.05     # still counted in Holm


def test_architecture_carries_gain(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch, f2_task_dir=0.95)
    r = A.analyze(fz)
    assert r["hypotheses"]["H5"]["status"] == "not supported"
    assert r["hypotheses"]["H5"]["difference"] == "demonstrated"
    assert r["reading"].startswith("The architecture carries part")


def test_refuses_smoke_and_foreign_design(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch, n=3)
    _write(fz, "qwen3b", "base", "neutral", 0.7, 0.0, smoke=True)
    with pytest.raises(SystemExit):
        A.analyze(fz)
    _write(fz, "qwen3b", "base", "neutral", 0.7, 0.0)
    other = {**fz, "n_confirm": 3}
    with pytest.raises(SystemExit):
        A.analyze(other)


def test_holm_and_tost_primitives():
    h = A.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert h["a"]["reject"] and h["b"]["reject"] and h["c"]["reject"]
    h = A.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert h["a"]["reject"] and not h["b"]["reject"] and not h["c"]["reject"]
    rng = np.random.default_rng(3)
    assert A.tost(rng.normal(0, 0.05, 60), 0.1)["p"] < 0.01
    assert A.tost(rng.normal(0.3, 0.05, 60), 0.1)["p"] > 0.5


def test_grid_keeps_h3_h5_reading_when_h1_not_applicable(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch, f2_task_neutral=0.75, f2_anchor=0.0)
    r = A.analyze(fz)
    assert r["reading"].startswith("The directive gain is architecture-free; the anchor "
                                   "question does not arise in F2")
    assert "from the objective" not in r["reading"]


def test_unscoreable_run_does_not_crash_the_analysis(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch)
    t = D.Train("qwen3b", "F1", "probe", "sel", 3.0, 1e-3, 100)
    p = S.cell_path(D.Eval("qwen3b", t.key, "neutral"))
    c = S.read_json(p)
    c["summary"].update({"pass": 0.0, "joint": 0.0, "mean_red": None})
    S.write_json(p, c)
    r = A.analyze(fz)
    assert r["secondary"]["write_alone_mean_red_F1"]["n"] == N - 1
    assert r["hypotheses"]["H1"]["n"] == N


def test_pilot_seeds_in_the_directory_are_ignored(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch)
    t = D.Train("qwen3b", "F1", "probe", "sel", 3.0, 1e-3, 50)       # a pilot seed
    ev = D.Eval("qwen3b", t.key, "neutral")
    S.write_json(S.cell_path(ev), {"meta": {"job": ev.__dict__, "smoke": False,
                                            "frozen_sha": None},
                                   "summary": {"pass": 0.1, "joint": 0.0, "mean_red": 0.0}})
    r = A.analyze(fz)                  # must not refuse on the pilot cell's missing SHA
    assert r["hypotheses"]["H2"]["n"] == 2 * N


def test_excluded_group_is_replaced_and_skipped(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch, n=N + 1)     # cells exist for seeds 100..148
    S.write_json(S.exclusion_path("qwen3b", "F2", 103), {"seed": 103})
    r = A.analyze(fz)
    assert r["excluded_nonfinite_groups"]["F2"] == [103]
    assert r["hypotheses"]["H1"]["n"] == N          # 103 dropped, 148 takes its place
    assert r["hypotheses"]["H4"]["n"] == N - 1      # pairing across families: common seeds


def test_per_run_gate_check_fails_on_an_off_target_cell(tmp_path, monkeypatch):
    fz = simulate(tmp_path, monkeypatch)
    t = D.Train("qwen3b", "F1", "probe", "sel", 3.0, 1e-3, 100)
    p = S.cell_path(D.Eval("qwen3b", t.key, "neutral"))
    c = S.read_json(p)
    c["meta"]["adapter_achieved_gate"] = 0.25
    S.write_json(p, c)
    r = A.analyze(fz)
    assert not r["checks"]["3_gate_health"]["ok"]
