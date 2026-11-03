"""CPU tests for the third-seed tooling (actreg2.factors_report, jobs(names=...))."""
import pytest
from actreg2 import factors_jobs as J
from actreg2 import factors_report as R


def test_set_name_strips_lr_suffix():
    names = {R.set_name(c) for c in J.cells("s5")}
    assert "s5.qwen3b.ref" in names and "s5.qwen3b.bs4" in names
    assert "s5.sc2_3b.F2@probe" in names and not any(".lr" in n for n in names)
    assert {R.set_name(c) for c in J.cells("s4")} >= {"s4.qwen3b.F1", "s4.qwen3b.F2"}


def test_jobs_names_filter_keeps_only_named_cells():
    cs = J.cells("s5")
    keep = {c.name for c in cs if R.set_name(c) == "s5.qwen3b.ref"}
    js = J.jobs("s5", (702,), names=keep)
    trains = [j for j in js if isinstance(j, J.FTrain)]
    assert len(trains) == len(keep)
    assert all(j.seed == 702 and j.model == "qwen3b" for j in trains)
    assert len(J.jobs("s5", (702,))) > len(js)


def test_select_rule_safe_floor_and_ties(monkeypatch):
    monkeypatch.setattr(R, "base_rate", lambda *a: 0.50)
    rows = {1e-4: {"model": "m", "V_neutral_pass": 0.46, "V_directive_joint": 0.3},
            3e-4: {"model": "m", "V_neutral_pass": 0.44, "V_directive_joint": 0.9},
            1e-3: {"model": "m", "V_neutral_pass": 0.60, "V_directive_joint": 0.3}}
    assert R.select(rows) == (1e-4, True)          # 3e-4 unsafe; tie 0.3 -> lower lr
    rows[3e-4]["V_neutral_pass"] = 0.45
    assert R.select(rows) == (3e-4, True)
    for r in rows.values():
        r["V_neutral_pass"] = 0.1
    assert R.select(rows) == (1e-4, False)


def test_s7_one_cell_per_layer_shares_s6_single_layer_trainings():
    cs = J.cells("s7")
    for m in J.S7_MODELS:
        mc = [c for c in cs if c.model == m]
        assert sorted(c.spec.lora_layers for c in mc) == [(d,) for d in range(J.N_LAYERS[m])]
        assert all(c.spec.kind == "F2" and c.spec.lr == J.S7_LR for c in mc)
    s6 = {J.FTrain(c.model, c.spec, 700).key for c in J.cells("s6")}
    s7 = {J.FTrain(c.model, c.spec, 700).key for c in cs}
    assert s6 & s7                                   # top1 / last1 / rand1 at 3e-4 are reused
    ev = [j for j in J.jobs("s7", (700,)) if isinstance(j, J.FEval) and j.train]
    assert {j.part for j in ev} == {"T"}


def test_s7_report_stats():
    from actreg2 import s7_report as S
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert S.perm_p(list(range(12)), list(range(12)), n=500) < 0.01
    z = list(range(10))
    assert S.partial_spearman([3, 1, 4, 1.5, 5, 9, 2, 6, 7, 0], [3, 1, 4, 1.5, 5, 9, 2, 6, 7, 0], z) == pytest.approx(1.0)
