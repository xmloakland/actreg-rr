"""CPU tests for the completion addendum of gap study G3 (runs_gap/rank/ADDENDUM_completion.md):
`--rerun-r8` reruns K's r8 cells in this study's tree while the default still shares them; the
report reads K's r8 cells by default (the earlier report reproduces) and the rerun ones under
`rerun_r8`; the completion report puts K's values beside the contrasts and diffs the verdicts."""
import json
import os
import shutil

import numpy as np
import pytest

from actreg2 import factors_jobs as J
from actreg2 import gap_rank as GR
from actreg2 import gap_rank_completion as GC
from actreg2 import gap_rank_jobs as G
from actreg2 import gap_rank_report as GRR

from test_gap_rank import _tiny_env, _fake_gate


def _write(p, obj):
    os.makedirs(os.path.dirname(str(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _side(s, norm):
    return {"diag": {"order_head": [s, 1, 2], "steps": 200, "loss_trace": [1.0, 0.5], "n_params": 10,
                     "points": {"200": {"edit_norm": norm}}}}


def _synthetic(tmp_path, monkeypatch):
    """A full new tree (every cell, r8 included) plus a K-like shared tree whose r8 cells pass
    every task (a marker), except qwen3b 1e-4 s702 which K never ran."""
    out, shared = tmp_path / "out", tmp_path / "shared"
    monkeypatch.setenv("ACTREG2_OUT", str(out))
    monkeypatch.setattr(G, "SHARED_OUT", str(shared))
    monkeypatch.setattr(G, "SHARE", True)
    monkeypatch.setattr(G, "SHARE_BASE", True)
    monkeypatch.setattr(GRR.C, "secondary", lambda c, seeds: {"stub": True})
    rng = np.random.RandomState(2)
    recs = lambda n, p: [{"test_pass": bool(rng.rand() < p), "joint": bool(rng.rand() < p / 2),
                          "mean_red": 0.0, "gen": "", "id": i} for i in range(n)]
    for m in G.MODELS:
        for pr in J.PROMPTS:
            _write(out / m / "cells" / ("fxA__base-%s__%s.json" % (m, pr)), {"recs": recs(66, 0.7)})
    for c in G.cells():
        for s in c.seeds:
            t = J.FTrain(c.model, c.spec, s)
            _write(out / c.model / "sidecars" / (t.key + ".json"), _side(s, float(c.rank * c.scale + rng.rand())))
            for pr in J.PROMPTS:
                _write(out / c.model / "cells" / (J.FEval(c.model, t, pr, "T").key + ".json"),
                       {"recs": recs(36, 0.8 - 0.01 * c.rank), "summary": {"pass": 0.5}})
            if c.rank == 8 and not (c.model == "qwen3b" and s == 702):
                _write(shared / c.model / "adapters" / (t.key + ".json"), _side(s, 99.0))
                (shared / c.model / "adapters" / (t.key + ".pt")).write_bytes(b"x")
                for pr in J.PROMPTS:
                    _write(shared / c.model / "cells" / (J.FEval(c.model, t, pr, "T").key + ".json"),
                           {"recs": [{"test_pass": True, "joint": True, "gen": "k", "id": i} for i in range(36)],
                            "summary": {"pass": 1.0}})
    gate = {"passed": False, "r8_passed": True, "base_passed": False}
    _write(out / "repro" / "gate.json", gate)
    return out, shared, gate


def test_load_order_default_vs_rerun(tmp_path, monkeypatch):
    out, shared, gate = _synthetic(tmp_path, monkeypatch)
    c8 = GRR.cell("qwen3b", 8, 1e-4)
    with GRR.reading(gate):                                   # the earlier report's reading
        assert G.SHARE and not G.SHARE_BASE
        m = GRR.arr(c8, "neutral", "pass")
        assert (m[:2] == 1).all() and not (m[2] == 1).all()   # K's s700/701, this tree's s702
        assert GRR.edit_norm(c8) == pytest.approx((99.0 * 2 + GRR.sidecar(c8, 702)["points"]["200"]["edit_norm"]) / 3)
        assert GRR.k_r8_beside(gate) is None
    with GRR.reading(gate, rerun_r8=True):
        assert not G.SHARE and not G.SHARE_BASE
        assert not (GRR.arr(c8, "neutral", "pass")[:2] == 1).all()
        assert GRR.edit_norm(c8) < 99.0
        assert GRR.k_r8_beside(gate)["qwen3b.r8.lr0.0001"]["K_T_neutral_pass_mean"] == 1.0
    assert G.SHARE and G.SHARE_BASE                           # restored


def test_completion_report(tmp_path, monkeypatch):
    out, shared, gate = _synthetic(tmp_path, monkeypatch)
    with GRR.reading(gate):
        old = GRR.evaluate(gate)
    oldp = tmp_path / "old.json"
    oldp.write_text(json.dumps(old))
    res = GC.build(str(oldp))
    kb = res["completion"]["k_r8_beside"]
    assert len(kb) == 3 + 2 + 3
    assert kb["fx__qwen3b__F2@all__bs1__st200__lr0.0001__s702"]["K"] is None
    row = kb["fx__sc2_3b__F2@all__bs1__st200__lr0.0003__s700"]
    assert row["K"]["T_neutral_pass"] == 1.0 and row["K"]["edit_norm"] == 99.0
    assert row["rerun"]["edit_norm"] < 99.0 and row["training"]["order_head_identical"]
    cmp_ = res["completion"]["comparison"]
    assert set(cmp_["combined"]) == {"R2", "R3", "R4", "R5"}
    r3 = cmp_["contrasts"]["R3 qwen3b r4 - r8"]
    assert r3["old"]["value"] != r3["new"]["value"]           # r8 side changed, r4 side did not
    r2 = cmp_["contrasts"]["R2 qwen3b.r4 - base"]
    assert r2["old"]["value"] == r2["new"]["value"]           # R2 does not involve r8
    assert res["R2"]["per_model"]["qwen3b"]["by_arm"]["qwen3b.r8"]["role"] == "known (r8, rerun in this tree)"
    md = GC.markdown(res)
    assert "completion report" in md and "| R3 |" in md
    json.dumps(res)


def test_completion_refuses_missing_rerun(tmp_path, monkeypatch):
    out, shared, gate = _synthetic(tmp_path, monkeypatch)
    t = J.FTrain("sc2_3b", J.FSpec("F2", 3e-4), 701)
    os.remove(out / "sc2_3b" / "cells" / (J.FEval("sc2_3b", t, "directive", "T").key + ".json"))
    with pytest.raises(SystemExit):
        GC.build(str(tmp_path / "unused.json"))


def test_runner_rerun_r8(tmp_path, monkeypatch, tok, model, probe):
    """Default run shares K's r8 cells after a passed r8 gate; --rerun-r8 trains and evaluates them in
    this tree (same keys) and never writes the shared tree."""
    shared = tmp_path / "shared"
    out = _tiny_env(tmp_path, monkeypatch, tok, model, probe, shared)
    _fake_gate(out, False)
    GR.main(["--run", "--no-lock"])                           # builds every cell, to seed the K-like tree
    t8 = J.FTrain("qwen3b", G.rank_spec(8, 1e-3), 700)
    (shared / "qwen3b" / "adapters").mkdir(parents=True)
    (shared / "qwen3b" / "cells").mkdir(parents=True)
    shutil.copy(tmp_path / "adapters" / "qwen3b" / (t8.key + ".pt"), shared / "qwen3b" / "adapters")
    shutil.copy(out / "qwen3b" / "sidecars" / (t8.key + ".json"), shared / "qwen3b" / "adapters")
    for p in J.PROMPTS:
        shutil.copy(out / "qwen3b" / "cells" / (J.FEval("qwen3b", t8, p, "T").key + ".json"), shared / "qwen3b" / "cells")
    before = sorted(os.listdir(shared / "qwen3b" / "cells")) + sorted(os.listdir(shared / "qwen3b" / "adapters"))
    out2 = tmp_path / "out2"
    monkeypatch.setenv("ACTREG2_OUT", str(out2))
    monkeypatch.setenv("ACTREG2_GAP_ADAPTERS", str(tmp_path / "adapters2"))
    os.makedirs(out2 / "repro")
    (out2 / "repro" / "gate.json").write_text(json.dumps({"passed": False, "r8_passed": True, "base_passed": False}))
    res = GR.main(["--run", "--no-lock"])                     # default: r8 shared, base rerun
    assert res["shared"] == 3 and res["done"] == 2 + 2 + 4
    assert not (out2 / "qwen3b" / "sidecars" / (t8.key + ".json")).exists()
    res2 = GR.main(["--run", "--no-lock", "--rerun-r8"])
    assert res2["shared"] == 0 and res2["done"] == 1 + 2 and res2["remaining"] == 0
    assert (tmp_path / "adapters2" / "qwen3b" / (t8.key + ".pt")).exists()
    assert (out2 / "qwen3b" / "sidecars" / (t8.key + ".json")).exists()
    assert all((out2 / "qwen3b" / "cells" / (J.FEval("qwen3b", t8, p, "T").key + ".json")).exists() for p in J.PROMPTS)
    assert sorted(os.listdir(shared / "qwen3b" / "cells")) + sorted(os.listdir(shared / "qwen3b" / "adapters")) == before
    logs = sorted(os.listdir(out2 / "logs"))
    text = (out2 / "logs" / logs[-1]).read_text(encoding="utf-8")
    assert "--rerun-r8" in text and "fail action applied in full" in text and "END exit=0" in text

