"""CPU tests for gap study G3, the LoRA rank study (actreg2.gap_rank*): the job list, keys shared
with K's rank-8 cells, the alpha rule and the scale arm, routing (shared cells read, never written),
the GPU lock and its deferral, the reproduction gate, the resumable runner end to end on the tiny
Qwen2 model, and the report's helpers."""
import json
import os
import shutil

import numpy as np
import pytest
import torch

from actreg2 import config as K
from actreg2 import design as D
from actreg2 import factors_jobs as J
from actreg2 import factors_run as FR
from actreg2 import factors_train as FT
from actreg2 import gap_rank as GR
from actreg2 import gap_rank_jobs as G
from actreg2 import gap_rank_repro as GP
from actreg2 import gap_rank_report as GRR
from actreg2 import run as R


# --------------------------------------------------------------------- job list and keys
def test_job_list():
    cs = G.cells()
    assert len(cs) == 5 + 4 + 3 == 12 and len({c.name for c in cs}) == 12
    assert len({(c.model, c.spec) for c in cs}) == 12
    assert {(c.model, c.lr, c.rank, c.alpha) for c in cs} == (
        {("qwen3b", 1e-4, r, 2.0 * r) for r in G.RANKS} | {("qwen3b", 1e-4, 32, 32.0)}
        | {("sc2_3b", 3e-4, r, 2.0 * r) for r in G.RANKS} | {("qwen3b", 3e-4, r, 2.0 * r) for r in (4, 8, 32)})
    for c in cs:
        assert c.spec.kind == "F2" and c.spec.lora_layers is None and c.spec.bs == 1
        assert c.spec.steps == 200 and c.spec.examples_seen == 200
        assert c.seeds == ((700, 701) if (c.model, c.lr) == ("qwen3b", 3e-4) else (700, 701, 702))
        assert c.scale == (1.0 if c.level == "qwen3b.r32a32" else 2.0)
    js = G.jobs()
    keys = [j.key for j in js]
    assert len(keys) == len(set(keys)) == 4 + 33 * 3
    ev = [j for j in js if isinstance(j, J.FEval) and j.train is not None]
    assert {j.part for j in ev} == {"T"} and {j.prompt for j in ev} == set(J.PROMPTS)
    assert [j.key for j in js[:2]] == ["fxA__base-qwen3b__neutral", "fxA__base-qwen3b__directive"]
    tr = [j for j in js if isinstance(j, J.FTrain)]
    order = [(j.model, j.spec.lr) for j in tr]
    assert order.index(("sc2_3b", 3e-4)) < order.index(("qwen3b", 3e-4))      # neighbour runs last
    assert all(o == ("qwen3b", 3e-4) for o in order[-6:])


def test_rank8_cells_share_k_keys():
    """r8 = K's F2@all: equal spec, equal training and evaluation keys; other arms never collide."""
    k_keys = {j.key for st in ("s4", "s5") for j in J.jobs(st, (700, 701, 702))}
    for c in G.cells():
        t = J.FTrain(c.model, c.spec, 700)
        if c.rank == 8:
            assert type(c.spec) is J.FSpec and c.spec == J.FSpec("F2", c.lr)
            assert t.key == "fx__%s__F2@all__bs1__st200__lr%s__s700" % (c.model, J.lr_s(c.lr))
            assert t.key in k_keys and J.FEval(c.model, t, "neutral", "T").key in k_keys
        else:
            assert t.key not in k_keys
    s1 = G.rank_spec(32, 1e-4, 32)
    assert J.FTrain("qwen3b", s1, 700).key == "fx__qwen3b__F2r32a32@all__bs1__st200__lr0.0001__s700"
    assert J.FTrain("qwen3b", G.rank_spec(16, 1e-4), 700).key == "fx__qwen3b__F2r16@all__bs1__st200__lr0.0001__s700"
    assert G.rank_spec(16, 1e-4) == G.rank_spec(16, 1e-4, 32)            # explicit 2r == default
    with pytest.raises(ValueError):
        G.RSpec("F2", 3e-4, rank=8)
    with pytest.raises(ValueError):
        G.RSpec("F1", 3e-4, layer=2, rank=16)
    assert G.cell_of(J.FTrain("qwen3b", s1, 700)).name == "qwen3b.r32a32.lr0.0001"


@pytest.mark.skipif(not os.path.isdir(os.path.join(G.SHARED_OUT, "qwen3b", "cells")),
                    reason="K's runs_factors cells not present")
def test_real_shared_cells_found():
    """On this machine: K's r8 trainings and T cells are found; only qwen3b 1e-4 seed 702 is new."""
    shared, new = G.split_shared(G.jobs())
    for c in [x for x in G.cells() if x.rank == 8]:
        for s in c.seeds:
            t = J.FTrain(c.model, c.spec, s)
            want = not (c.model == "qwen3b" and s == 702)
            assert G.train_is_shared(t) == want
            assert all(G.eval_is_shared(J.FEval(c.model, t, p, "T")) == want for p in J.PROMPTS)
    assert sum(isinstance(j, J.FTrain) for j in shared) == 7
    assert sum(isinstance(j, J.FTrain) for j in new) == 26
    assert sum(isinstance(j, J.FEval) for j in new) == 52
    for t in GP.gate_trainings():
        assert G.train_is_shared(t)


def test_share_flags(monkeypatch):
    monkeypatch.setattr(G, "SHARE", False)
    t = J.FTrain("qwen3b", J.FSpec("F2", 1e-4), 700)
    assert not G.train_is_shared(t) and not G.eval_is_shared(J.FEval("qwen3b", t, "neutral", "T"))
    if os.path.isdir(os.path.join(G.SHARED_OUT, "qwen3b", "cells")):
        assert G.eval_is_shared(J.FEval("qwen3b", None, "neutral", "A"))
        monkeypatch.setattr(G, "SHARE_BASE", False)
        assert not G.eval_is_shared(J.FEval("qwen3b", None, "neutral", "A"))


# --------------------------------------------------------------------- alpha rule, scale arm
def test_alpha_rule_and_scale_arm(model):
    assert K.FAMILIES["F2"]["rank"] == 8 and K.FAMILIES["F2"]["alpha"] == 16.0
    n = {}
    for r in G.RANKS:
        fam = K.FAMILIES[G.family_of(r)]
        assert fam["rank"] == r and fam["alpha"] == 2 * r and fam["targets"] == K.FAMILIES["F2"]["targets"]
        iv = FT.build_iv(model, G.rank_spec(r, 3e-4), 2)
        assert iv.family == G.family_of(r) and {m.rank for m in iv.lora.values()} == {r}
        assert {m.scale for m in iv.lora.values()} == {2.0} and len(iv.lora) == 7 * 4
        n[r] = iv.n_params()
    assert all(n[r] == n[8] * r // 8 for r in G.RANKS)
    iv = FT.build_iv(model, G.rank_spec(32, 1e-4, 32), 2)
    assert iv.family == "F2r32a32" and {m.scale for m in iv.lora.values()} == {1.0}
    assert G.rank_spec(8, 3e-4).nx_spec().family == "F2"


def test_rank_adapter_roundtrip(model, tok, rows, tmp_path):
    from actreg2 import nextexp as NX
    from actreg2 import trainer as T
    ex, _ = T.build_examples(tok, rows[:4], torch.device("cpu"))
    sp = G.rank_spec(32, 1e-3, 32)
    iv, diag = FT.train_fx(model, ex, make_iv=lambda: FT.build_iv(model, sp, 2), seed=700, steps=3, lr=sp.lr)
    assert diag["n_params"] == iv.n_params() and diag["points"][3]["edit_norm"] > 0
    p = str(tmp_path / "a.pt")
    FT.save_adapter(iv, p, {})
    back = NX.load_iv(model, p)
    assert back.family == "F2r32a32" and {m.scale for m in back.lora.values()} == {1.0}
    for n_, m in iv.lora.items():
        assert torch.equal(m.B.detach().cpu(), back.lora[n_].B.detach().cpu())


# --------------------------------------------------------------------- output, routing, lock
def test_output_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", K.OUT)
    monkeypatch.delenv("ACTREG2_OUT", raising=False)
    assert GR.resolve_out() == os.path.abspath(G.GAP_OUT)
    for name in G.FORBIDDEN:
        with pytest.raises(SystemExit):
            GR.resolve_out(os.path.join(K.REPO, name))
        with pytest.raises(SystemExit):
            GR.resolve_out(os.path.join(K.REPO, name, "rank"))
    with pytest.raises(SystemExit):
        GR._guard(os.path.join(K.REPO, "runs_factors", "qwen3b", "cells", "x.json"))
    GR._guard(str(tmp_path / "x.json"))


def test_routing_restores_and_refuses_shared_writes(tmp_path):
    before = {k: getattr(FR, k) for k in ("adapter_path", "sidecar", "cell_path", "done", "write_new")}
    save = FT.save_adapter
    with GR.routed(str(tmp_path / "out"), str(tmp_path / "ad")) as P:
        assert FR.cell_path is P["cell_path"]
        t = J.FTrain("qwen3b", G.rank_spec(16, 3e-4), 700)
        assert FR.adapter_path(t).startswith(str(tmp_path / "ad"))
        assert FR.sidecar(t).startswith(str(tmp_path / "out"))
        with pytest.raises(SystemExit):
            FR.write_new(os.path.join(G.SHARED_OUT, "qwen3b", "cells", "never.json"), {})
        with pytest.raises(SystemExit):
            FT.save_adapter(None, os.path.join(G.SHARED_OUT, "qwen3b", "adapters", "never.pt"), {})
    assert {k: getattr(FR, k) for k in before} == before and FT.save_adapter is save


def test_gpu_lock_and_deferral(tmp_path, monkeypatch):
    d, pend = str(tmp_path / "gpu_lock"), tmp_path / "RUN_PENDING"
    with GR.gpu_lock("test purpose", 0.01, lock_dir=d, defer_to=str(pend)):
        txt = open(os.path.join(d, "owner.txt"), encoding="utf-8").read()
        assert "pid %d" % os.getpid() in txt and "test purpose" in txt
    assert not os.path.exists(d)
    pend.write_text("G1")
    waits = []

    def fake_sleep(s):
        waits.append(s)
        pend.unlink()                       # the higher-priority job starts and clears its flag
    monkeypatch.setattr(GR.time, "sleep", fake_sleep)
    with GR.gpu_lock("p", 0.01, lock_dir=d, defer_to=str(pend)):
        assert os.path.exists(d)
    assert waits == [0.01] and not os.path.exists(d)


# --------------------------------------------------------------------- gate comparisons
def _diag(order, loss, norm):
    return {"diag": {"order_head": order, "loss_trace": loss, "steps": len(loss), "n_params": 1,
                     "points": {str(len(loss)): {"edit_norm": norm}}}}


def test_gate_comparisons():
    ref = _diag([1, 2], [1.0, 0.5], 2.0)
    assert GP.compare_training(_diag([1, 2], [1.00005, 0.50002], 2.01), ref)["passed"]
    assert not GP.compare_training(_diag([2, 1], [1.0, 0.5], 2.0), ref)["passed"]
    assert not GP.compare_training(_diag([1, 2], [1.0, 0.501], 2.0), ref)["passed"]
    assert not GP.compare_training(_diag([1, 2], [1.0, 0.5], 2.03), ref)["passed"]
    recs = [{"test_pass": i % 2, "joint": i % 3 == 0, "gen": "g%d" % i} for i in range(36)]
    one = [dict(r) for r in recs]
    one[0]["test_pass"] = 1 - one[0]["test_pass"]
    two = [dict(r) for r in one]
    two[1]["test_pass"] = 1 - two[1]["test_pass"]
    assert GP.compare_cell(one, recs, "neutral")["passed"] and not GP.compare_cell(two, recs, "neutral")["passed"]
    assert GP.compare_cell(two, recs, "directive")["passed"]               # directive gates on joint
    a = [{"test_pass": 0, "joint": False}] * 30 + recs
    assert GP.compare_base(recs, a)["passed"] and not GP.compare_base(one, a)["passed"]
    assert len(GP.gate_jobs()) == 2 * (2 + 1 + 2)


# --------------------------------------------------------------------- runner end to end
TINY_PLAN = (("qwen3b", 1e-3, (700,), ((4, 8.0), (8, 16.0), (32, 32.0))),)


def _tiny_env(tmp_path, monkeypatch, tok, model, probe, shared):
    out = tmp_path / "out"
    monkeypatch.setenv("ACTREG2_OUT", str(out))
    monkeypatch.setenv("ACTREG2_GAP_ADAPTERS", str(tmp_path / "adapters"))
    monkeypatch.setattr(K, "OUT", str(out))
    monkeypatch.setattr(R, "SMOKE", True)
    monkeypatch.setattr(G, "PLAN", TINY_PLAN)
    monkeypatch.setattr(G, "SHARED_OUT", str(shared))
    monkeypatch.setattr(G, "SHARE", True)
    monkeypatch.setattr(G, "SHARE_BASE", True)
    monkeypatch.setattr(J, "read_layer", lambda m: 2)
    monkeypatch.setattr(J, "N_VAL", 2)                         # smoke: V = 2 tasks, T = the rest
    monkeypatch.setattr(GP, "N_T", 1)
    monkeypatch.setattr(GP, "MIN_AGREE", 1)
    monkeypatch.setattr(GP, "GATE_TRAININGS", (("qwen3b", 1e-3),))
    monkeypatch.setattr(GP, "gate_trainings", lambda: [J.FTrain("qwen3b", J.FSpec("F2", 1e-3), 700)])
    monkeypatch.setattr(R.Session, "loader", staticmethod(lambda m: (tok, model, probe)))
    fzp = tmp_path / "frozen" / "design.json"
    fzp.parent.mkdir()
    fzp.write_text(json.dumps({"F2": {"lambda": 0.3, "lr": 3e-4, "loss_scale": 1.0, "grad_ckpt": False}}))
    monkeypatch.setattr(D, "FROZEN", str(fzp))
    return out


def _fake_gate(out, passed: bool):
    os.makedirs(out / "repro")
    (out / "repro" / "gate.json").write_text(json.dumps(
        {"passed": passed, "r8_passed": passed, "base_passed": passed}))


def test_runner_gate_shares_resumes_and_logs(tmp_path, monkeypatch, tok, model, probe):
    shared = tmp_path / "shared"
    out = _tiny_env(tmp_path, monkeypatch, tok, model, probe, shared)
    # 1) a failed gate record: nothing is shared, every job runs (2 base, 3 trainings, 6 T cells)
    _fake_gate(out, False)
    res = GR.main(["--run", "--no-lock"])
    assert res["remaining"] == 0 and res["done"] == 2 + 3 + 6 and res["shared"] == 0
    assert res["gate_passed"] is False
    res2 = GR.main(["--run", "--no-lock"])
    assert res2["done"] == 0 and res2["skipped"] == 11
    text = (out / "logs" / sorted(os.listdir(out / "logs"))[0]).read_text(encoding="utf-8").splitlines()
    assert "START command:" in text[0] and "actreg2.gap_rank" in text[0]
    assert "commit:" in text[1] and '"torch"' in text[2]
    assert any("GATE FAILED" in l for l in text)
    assert sum(" TRAIN fx__" in l for l in text) == 3 and sum(" EVAL fx" in l for l in text) == 8
    assert "END exit=0" in text[-1]
    assert not (out / "qwen3b" / "adapters").exists()
    side = json.load(open(out / "qwen3b" / "sidecars" /
                          (J.FTrain("qwen3b", G.rank_spec(32, 1e-3, 32), 700).key + ".json")))
    assert side["job"]["spec"]["rank"] == 32 and side["job"]["spec"]["alpha"] == 32.0
    # 2) K-like shared tree: the r8 training + its T cells + the base A cells
    t8 = J.FTrain("qwen3b", G.rank_spec(8, 1e-3), 700)
    (shared / "qwen3b" / "adapters").mkdir(parents=True)
    (shared / "qwen3b" / "cells").mkdir(parents=True)
    shutil.copy(tmp_path / "adapters" / "qwen3b" / (t8.key + ".pt"), shared / "qwen3b" / "adapters")
    shutil.copy(out / "qwen3b" / "sidecars" / (t8.key + ".json"), shared / "qwen3b" / "adapters")
    kept = [J.FEval("qwen3b", None, p, "A") for p in J.PROMPTS] + [J.FEval("qwen3b", t8, p, "T") for p in J.PROMPTS]
    for e in kept:
        shutil.copy(out / "qwen3b" / "cells" / (e.key + ".json"), shared / "qwen3b" / "cells")
    # 3) a fresh tree runs the real gate (CPU: reproduces exactly), then shares r8 and base
    out2 = tmp_path / "out2"
    monkeypatch.setenv("ACTREG2_OUT", str(out2))
    monkeypatch.setenv("ACTREG2_GAP_ADAPTERS", str(tmp_path / "adapters2"))
    res3 = GR.main(["--run", "--no-lock"])
    gate = json.load(open(out2 / "repro" / "gate.json"))
    assert gate["passed"] and gate["r8_passed"] and gate["base_passed"], gate
    assert "error" in gate["code_diff"] or gate["code_diff"]["ref"] == GP.REF_COMMIT
    assert res3["gate_passed"] and res3["shared"] == 1 + 2 + 2 and res3["done"] == 2 + 4
    assert not (tmp_path / "adapters2" / "qwen3b" / (t8.key + ".pt")).exists()
    assert (tmp_path / "adapters2" / "repro" / "qwen3b" / (t8.key + ".pt")).exists()
    assert sorted(os.listdir(shared / "qwen3b" / "cells")) == sorted(e.key + ".json" for e in kept)
    # 4) the report's order check and edit norms read both trees
    with GRR.reading(gate):
        oc = GRR.order_check()
        assert oc["identical"] and oc["groups"] == 1
        assert all(GRR.edit_norm(c) is not None for c in G.cells())


# --------------------------------------------------------------------- report helpers
def test_report_helpers():
    assert GRR.equivalence({"lo": -0.08, "hi": 0.09}, 0.10) == "held"
    assert GRR.equivalence({"lo": 0.11, "hi": 0.3}, 0.10) == "not held"
    assert GRR.equivalence({"lo": -0.2, "hi": 0.05}, 0.10) == "not resolved"
    assert GRR.noninferior({"lo": -0.09, "hi": 0.3}, 0.10) == "held"
    assert GRR.noninferior({"lo": -0.3, "hi": -0.11}, 0.10) == "not held"
    assert GRR.noninferior({"lo": -0.2, "hi": 0.05}, 0.10) == "not resolved"
    assert GRR.combine(["held", "held"]) == "held"
    assert GRR.combine(["held", "not resolved"]) == "not resolved"
    assert GRR.combine(["not resolved", "not held"]) == "not held"
    rng = np.random.RandomState(0)
    a = (rng.rand(3, 36) < 0.8).astype(float)
    d = GRR.hier_diff(a, a.copy(), 0.90, b=500)
    assert d["value"] == 0 and d["lo"] == 0 and d["hi"] == 0
    b = a.copy()
    b[:, :9] = 0
    d2 = GRR.hier_diff(a, b, 0.90, b=500)
    assert d2["value"] == pytest.approx(a.mean() - b.mean()) and d2["lo"] > 0
    d3 = GRR.hier_diff(a, a[0], 0.95, b=500)                    # a 1-D arm: the base model
    assert np.isfinite(d3["lo"])


# --------------------------------------------------------------------- report end to end (synthetic)
def _write(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def test_report_runs_on_synthetic_cells(tmp_path, monkeypatch):
    """Every prediction and contrast of the frozen report evaluates on a full synthetic tree."""
    out = tmp_path / "out"
    monkeypatch.setenv("ACTREG2_OUT", str(out))
    monkeypatch.setattr(G, "SHARED_OUT", str(tmp_path / "empty"))
    monkeypatch.setattr(GRR.C, "secondary", lambda c, seeds: {"stub": True})
    rng = np.random.RandomState(1)
    recs = lambda n, p: [{"test_pass": bool(rng.rand() < p), "joint": bool(rng.rand() < p / 2),
                          "mean_red": 0.0, "gen": "", "id": i} for i in range(n)]
    for m in G.MODELS:
        for pr in J.PROMPTS:
            _write(str(out / m / "cells" / ("fxA__base-%s__%s.json" % (m, pr))), {"recs": recs(66, 0.7)})
    for c in G.cells():
        for s in c.seeds:
            t = J.FTrain(c.model, c.spec, s)
            _write(str(out / c.model / "sidecars" / (t.key + ".json")),
                   {"diag": {"order_head": [s, 1, 2], "steps": 200,
                             "points": {"200": {"edit_norm": float(c.rank * c.scale + rng.rand())}}}})
            for pr in J.PROMPTS:
                _write(str(out / c.model / "cells" / (J.FEval(c.model, t, pr, "T").key + ".json")),
                       {"recs": recs(36, 0.8 - 0.01 * c.rank), "summary": {"pass": 0.5}})
    gate = {"passed": False, "r8_passed": False, "base_passed": False}
    with GRR.reading(gate):
        res = GRR.evaluate(gate)
    assert set(res["verdicts"]) == {"R2", "R3", "R4", "R5"}
    assert all(v in ("held", "not held", "not resolved") for v in res["verdicts"].values())
    assert res["order_check"]["identical"]
    assert set(res["per_contrast"]["R3"]["qwen3b"]) == {"r4", "r16", "r32"}
    assert res["R2"]["per_model"]["sc2_3b"]["verdict"].startswith("no verdict")
    assert res["scale_arm"]["manipulation_check"]["within_25pct"] is not None
    assert res["R1_descriptive"]["label"] == "a 3x rate step vs an 8x rank step under alpha = 2r"
    assert res["R5"]["manipulation_check_a"]["passed"] is True
    assert "G3 rank study" in GRR.markdown(res)
    json.dumps(res)
