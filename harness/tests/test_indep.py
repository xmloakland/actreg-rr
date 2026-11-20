"""CPU test of actreg2.indep / indep_report on synthetic stored cells (no model, no GPU)."""
from __future__ import annotations

import os

import numpy as np


def _recs(n: int, p: float, rng, tag: str) -> list:
    return [{"test_pass": bool(rng.random() < p), "joint": bool(rng.random() < p / 2),
             "mean_red": 1.0, "gen": "%s%d" % (tag, rng.integers(0, 2))} for _ in range(n)]


def test_decide_and_report(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTREG2_OUT", str(tmp_path / "indep_runs"))
    import importlib
    from actreg2 import indep as I
    importlib.reload(I)
    I.K.OUT = str(tmp_path / "indep_runs")
    from actreg2 import indep_report as IR
    importlib.reload(IR)
    S, N, C = I.S, I.N, I.C
    rng = np.random.default_rng(1)
    model = "qwen3b"
    for pr in ("neutral", "directive"):
        S.write_json(N.cell_path(C.CEval(model, "base", pr, "A")), {"meta": {}, "recs": _recs(66, 0.6, rng, "b")})

    def store(spec, parts, seeds=None):
        for s in seeds or I.SEEDS:
            t = N.XTrain(model, spec, s)
            p = 0.9 if spec.lr == 1e-4 else (0.6 if spec.lr == 3e-4 else 0.2)
            S.write_json(N.sidecar(t), {"diag": {"loss_final": spec.lr * 10 + s * 1e-6}})
            for part in parts:
                n = I.N_VAL if part == "V" else 66 - I.N_VAL
                for pr in ("neutral", "directive"):
                    S.write_json(N.cell_path(C.CEval(model, t.key, pr, part, spec)),
                                 {"meta": {}, "recs": _recs(n, p, rng, "x")})

    for _, sp in I.all_cells(model):
        store(sp, ("V",))
    sel = I.decide(model)
    S.write_json(I.selected_path(model), sel)
    assert set(sel["groups"]) == set(I.GROUPS)
    for g in sel["groups"].values():
        assert len(g["candidates"]) in (3, 9)
        assert all(g["picks"][r] for r in I.RULES)
        assert g["picks"]["R-lowlr"].endswith("lr0.0001")
    assert set(sel["groups"]) == {"edit3_plain", "edit3_actreg"}
    for _, sp in I.picked_cells(model, sel):
        store(sp, ("T",))
    vt, t1 = I.ksweep_cells(model, sel)
    assert len(vt) == 4 and len(t1) == 2
    assert {len(sp.edit_layers) for _, sp in vt} == {2, 4}
    for _, sp in vt + t1:
        store(sp, ("V", "T"), I.KSEEDS)
    o = IR.build()
    assert o["pooled"]["n_groups"] == 2
    assert o["hypotheses"]["H1"]["diff"]["ci"] is not None
    assert len(o["ksweep"]) == 2 and all(r["k2"] and r["k4"] for r in o["ksweep"])
    assert len(o["approaches"]) == 2 and all(a["T_pass"] is not None for a in o["approaches"])
    md = IR.to_md(o)
    assert "Number of edits" in md
    os.makedirs(I.K.OUT, exist_ok=True)
