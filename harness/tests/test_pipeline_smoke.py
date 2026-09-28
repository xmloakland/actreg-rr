"""End-to-end smoke test on CPU: pilot -> report -> freeze -> blocks 1-4 -> rerun is a no-op.

Uses the tiny offline model for every model key, 3 tasks, 24-token generations and 4
training steps (run.SMOKE). Everything it writes is stamped smoke=True.
"""
import json
import os

import pytest

from actreg2 import config as K
from actreg2 import design as D
from actreg2 import freeze as FZ
from actreg2 import pilot as PL
from actreg2 import run as R
from actreg2 import store as S


@pytest.fixture()
def smoke(tmp_path, monkeypatch, tok, model, probe):
    monkeypatch.setattr(K, "OUT", str(tmp_path / "runs"))
    monkeypatch.setattr(R, "SMOKE", True)
    monkeypatch.setattr(PL, "SMOKE", True)
    monkeypatch.setattr(K, "F2_LAMBDA_GRID", [0.3, 3.0])
    monkeypatch.setattr(K, "F2_LR_GRID", [1e-3])
    monkeypatch.setattr(K, "RQ3_LAMBDA_GRID", [1.0])
    monkeypatch.setattr(K, "SEEDS", {**K.SEEDS, "pilot": [50, 51, 52], "pilot_f2": [60],
                                     "explore": [100], "rq3": [100]})
    monkeypatch.setattr(D, "FROZEN", str(tmp_path / "frozen" / "design.json"))
    monkeypatch.setattr(R.Session, "loader", staticmethod(lambda m: (tok, model, probe)))
    return tmp_path


def _allow_smoke_freeze(monkeypatch):
    real = S.read_json

    def read(path):
        obj = real(path)
        if isinstance(obj, dict):
            obj = {**obj, "smoke": False}
        return obj
    monkeypatch.setattr(S, "read_json", read)


def test_pipeline_end_to_end(smoke, monkeypatch):
    # --- pilot -------------------------------------------------------------------------
    PL.main(["--item", "sd"])
    PL.main(["--item", "f2grad"])
    PL.main(["--item", "f2feas"])
    PL.main(["--item", "f2calib"])
    PL.main(["--item", "rq3calib"])
    g = json.load(open(os.path.join(K.OUT, "qwen3b", "f2grad.json")))
    assert g["adequate"] and g["chosen_loss_scale"] == 1.0      # fp32 tiny model: no underflow
    assert g["full_objective_finite_at_chosen_scale"]
    # decode: compare the pilot's base cells with paper 1's (smoke: tiny model, so it fails;
    # the check must say so, and freeze must refuse without the explicit override)
    res = PL.decode_check()
    assert not res["ok"] and res["neutral"]["n"] == R.SMOKE_TASKS
    S.write_json(os.path.join(K.OUT, "qwen3b", "decode_check.json"), res)
    rep = PL.report(n_floor=2)
    assert rep["n"] == 3 and set(rep["required_per_family"]) == {"H1", "H2", "H3", "H4", "H5"}
    assert rep["n_confirm"] is None or rep["n_confirm"] >= 2
    fit = PL.fitcheck(*_fit_args(monkeypatch))
    assert fit["ok"] and fit["fits"]
    S.write_json(os.path.join(S.mdir(K.PRIMARY_MODEL, ""), "fitcheck.json"), fit)

    # every pilot training run passed the gate and distinctness guards (else it raised)
    led = [json.loads(l) for l in open(os.path.join(K.OUT, "ledger.jsonl"))]
    assert sum(r["kind"] == "distinct" for r in led) >= 3

    # --- freeze (refuses smoke artifacts unless we bypass that check for the test) --------
    with pytest.raises(SystemExit):
        FZ.main([])
    _allow_smoke_freeze(monkeypatch)
    rep_path = os.path.join(K.OUT, "pilot_report.json")
    S.write_json(rep_path, {**json.load(open(rep_path)), "n_confirm": 2})
    with pytest.raises(SystemExit):              # decode mismatch refuses by default
        FZ.main(["--accept-no-revision"])
    with pytest.raises(SystemExit):              # the tiny model has no Hub revision
        FZ.main(["--accept-decode-mismatch"])
    FZ.main(["--accept-decode-mismatch", "--accept-no-revision"])
    fz = D.load_frozen()
    assert fz["n_confirm"] == 2 and fz["F2"]["lambda"] in (0.3, 3.0)
    assert set(fz["taus"]) == {"qwen3b", "qwen7b", "sc2_3b", "granite3b"}
    assert fz["F2"]["loss_scale"] == 1.0 and "qwen3b" in fz["decoding"]
    with pytest.raises(SystemExit):              # already frozen
        FZ.main([])

    # --- blocks 1-4 --------------------------------------------------------------------
    for b in ("1", "2", "3", "4"):
        R.main(["--block", b])
    st = R.status(fz)
    assert all(st[b]["done"] == st[b]["jobs"] for b in st), st
    n1 = len(D.block_jobs("1", fz))
    assert n1 == 2 + 2 * 12                      # 2 deterministic + 2 seeds x (5 train + 7 eval)

    # every bench cell carries the frozen SHA, the task count and the smoke stamp
    c = S.read_json(S.cell_path(D.block_jobs("1", fz)[-1]))
    assert c["meta"]["frozen_sha"] == S.sha(fz) and c["meta"]["smoke"] is True
    assert len(c["recs"]) == R.SMOKE_TASKS

    # --- resumability: a second pass does nothing ----------------------------------------
    res = R.execute(D.block_jobs("1", fz), R.Session(fz))
    assert res["done"] == 0 and res["skipped"] == n1

    # --- the analysis runs on the real tree (pilot cells share the directory) ------------
    from actreg2 import analysis as A
    r = A.analyze(fz, allow_smoke=True)
    assert set(r["hypotheses"]) == {"H1", "H2", "H3", "H4", "H5"}
    assert r["hypotheses"]["H2"]["n"] == 2 * 2          # 2 seeds x 2 families
    assert r["checks"]["4_adapter_divergence"]["ok"]

    # --- a tampered adapter is refused at evaluation ------------------------------------
    last_eval = [j for j in D.block_jobs("1", fz) if isinstance(j, D.Eval)
                 and j.arm not in ("base", "incontext")][-1]
    os.remove(S.cell_path(last_eval))
    apath = os.path.join(S.mdir("qwen3b", "adapters"), last_eval.arm + ".pt")
    with open(apath, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(SystemExit):
        R.execute(D.block_jobs("1", fz), R.Session(fz))


def _fit_args(monkeypatch):
    from actreg2.trainer import build_examples
    tok, model, _ = R.Session.loader("qwen3b")
    rows = json.load(open(K.TRAIN_CORPUS))[:2]
    ex, _ = build_examples(tok, rows, model.device)
    return model, ex


def test_block_sizes_match_the_plan():
    fz = {"n_confirm": 48, "F2": {"lambda": 1.0, "lr": 3e-4},
          "rq3": {m: {"lambda": 1.0} for m in ("qwen7b", "sc2_3b", "granite3b")}}
    b1, b2 = D.block_jobs("1", fz), D.block_jobs("2", fz)
    ev = lambda js: [j for j in js if isinstance(j, D.Eval)]
    tr = lambda js: [j for j in js if isinstance(j, D.Train)]
    assert len(tr(b1)) == 5 * 48 and len(ev(b1)) == 7 * 48 + 2      # plan §7: 336 evals + base
    assert len(tr(b2)) == 5 * 48 and len(ev(b2)) == 7 * 48
    assert {j.seed for j in tr(b1)} == set(range(100, 148))
    b4 = D.block_jobs("4", fz)
    assert len(ev(b4)) == 3 * (5 * 24 + 2)
    total = sum(D.estimate(D.block_jobs(b, fz))["gpu_hours"] for b in "1234")
    assert 80 < total < 110                                          # plan §7.1: about 93-97
