"""CPU tests for the round-3 factor studies (actreg2.factors*), on the tiny Qwen2 model."""
import json
import os

import numpy as np
import pytest
import torch

from actreg2 import config as K
from actreg2 import design as D
from actreg2 import factors as FX
from actreg2 import factors_jobs as J
from actreg2 import factors_run as FR
from actreg2 import factors_train as FT
from actreg2 import nextexp as NX
from actreg2 import run as R
from actreg2 import trainer as T
from actreg2.modeling import get_layers
from conftest import _make_model


def _ex(tok, rows, n=6):
    ex, _ = T.build_examples(tok, rows[:n], torch.device("cpu"))
    return ex


def _f1(model, layer, read=2):
    return lambda: NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=layer),
                                        read)


# --------------------------------------------------------------------- default path unchanged
@pytest.mark.parametrize("family", ["F1", "F2"])
def test_bs1_loop_is_train_one_bit_for_bit(family, model, tok, probe, rows):
    """train_fx at batch size 1 (the S4 / ref path) reproduces trainer.train_one exactly,
    across an epoch boundary, for the residual edit and for LoRA (with a loss scale)."""
    ex = _ex(tok, rows, 4)
    spec = (NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=probe.layer) if family == "F1"
            else NX.Spec("F2", "task", 0.0, 3e-4))
    ls = 1.0 if family == "F1" else 1024.0
    mk = lambda: NX.make_intervention(model, spec, probe.layer)      # noqa: E731
    a, da = T.train_one(model, ex, np.ones(len(ex)), probe, family=family, objective="task",
                        lam=0.0, seed=11, steps=10, lr=spec.lr, loss_scale=ls, make_iv=mk)
    b, db = FT.train_fx(model, ex, make_iv=mk, seed=11, steps=10, lr=spec.lr, loss_scale=ls,
                        norm_every=3, diag_examples=ex if family == "F1" else None)
    assert torch.equal(a.flat(), b.flat())
    assert da["loss0"] == db["loss0"] and da["loss_final"] == db["loss_final"]
    assert da["loss_trace_every20"] == db["loss_trace"][::20]
    assert db["examples_seen"] == 10 and db["n_params"] == da["n_params"]


def test_trainer_module_has_no_factors_hook():
    """The factor studies add no option to trainer.train_one (its signature is unchanged)."""
    import inspect
    params = list(inspect.signature(T.train_one).parameters)
    assert params == ["model", "examples", "gates", "probe", "family", "objective", "lam",
                      "seed", "steps", "lr", "grad_ckpt", "loss_scale", "make_iv"]


# --------------------------------------------------------------------- checkpoints
def test_checkpoint_equals_shorter_run(model, tok, rows):
    """diag: the step-200 snapshot of a longer run (with diagnostics at every snapshot)
    equals a 200-step run bit for bit."""
    ex = _ex(tok, rows, 6)
    snaps = {}

    def keep(step, iv, point):
        snaps[step] = iv.flat().clone()
        assert point["edit_norm"] > 0 and point["edit_out_norm_tgt"] > 0
    long_iv, dl = FT.train_fx(model, ex, make_iv=_f1(model, 2), seed=5, steps=400, lr=1e-3,
                              ckpts=(200, 400), on_ckpt=keep, norm_every=20, diag_examples=ex)
    short_iv, ds = FT.train_fx(model, ex, make_iv=_f1(model, 2), seed=5, steps=200, lr=1e-3)
    assert torch.equal(snaps[200], short_iv.flat())
    assert torch.equal(snaps[400], long_iv.flat())
    assert dl["loss_trace"][:200] == ds["loss_trace"]
    assert [s for s, _ in dl["edit_norm_trace"]] == list(range(0, 401, 20))
    assert dl["edit_norm_trace"][0][1] == 0.0                      # B = 0 at init
    assert abs(dl["edit_norm_trace"][10][1] - dl["points"][200]["edit_norm"]) < 1e-6


def test_edit_norm_matches_dense_product(model, tok, rows):
    iv = _f1(model, 1)()
    with torch.no_grad():
        iv.module.B.weight.normal_()
    dense = float((iv.module.B.weight @ iv.module.A.weight).norm())
    assert abs(FT.edit_norm(iv) - dense) < 1e-4 * dense
    lo = NX.make_intervention(model, NX.Spec("F2", "task", 0.0, 1e-3, lora_layers=(1,)), 2)
    with torch.no_grad():
        for m in lo.lora.values():
            m.B.normal_()
    dense = np.sqrt(sum(float((m.scale * m.B @ m.A).norm()) ** 2 for m in lo.lora.values()))
    assert abs(FT.edit_norm(lo) - dense) < 1e-4 * dense


# --------------------------------------------------------------------- batch size
def test_grad_accumulation_equals_mean_loss(model, tok, rows):
    """One accumulated step over b examples gives the gradient of the mean of the
    per-example token-mean losses."""
    ex = _ex(tok, rows, 4)
    iv = _f1(model, 2)()
    with torch.no_grad():
        iv.module.B.weight.normal_(std=0.01)
    params = iv.parameters()
    for p in params:
        p.requires_grad_(True)
    batch = [3, 0, 2, 1]
    with iv.active():
        FT.accumulate(model, ex, batch, params)
        acc = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        FT.accumulate(model, ex, batch, params, loss_scale=1024.0)
        acc_ls = [p.grad.clone() for p in params]
        loss = torch.stack([model(input_ids=ex[i][0], labels=ex[i][1]).loss.float()
                            for i in batch]).mean()
        ref = torch.autograd.grad(loss, params)
    for a, b, r in zip(acc, acc_ls, ref):
        assert torch.allclose(a, r, rtol=1e-5, atol=1e-9)
        assert torch.allclose(b, r, rtol=1e-4, atol=1e-9)


def test_batches_are_consecutive_chunks_of_the_bs1_stream(model, tok, rows):
    ex = _ex(tok, rows, 5)
    _, d1 = FT.train_fx(model, ex, make_iv=_f1(model, 2), seed=3, steps=12, lr=1e-3)
    _, d4 = FT.train_fx(model, ex, make_iv=_f1(model, 2), seed=3, steps=3, lr=1e-3, bs=4)
    assert d4["examples_seen"] == d1["examples_seen"] == 12
    assert d4["order_head"] == d1["order_head"]
    assert len(d4["loss_trace"]) == 3
    assert J.FSpec("F1", 1e-3, layer=2, bs=8, steps=25).examples_seen == J.S5_EXAMPLES


# --------------------------------------------------------------------- locus / layer / full
def test_parameter_counts(model, tok):
    d, r = model.config.hidden_size, K.FAMILIES["F1"]["rank"]
    for lay in (0, 1, 3):
        assert FT.build_iv(model, J.FSpec("F1", 1e-3, layer=lay), 2).n_params() == 2 * r * d
    def lora_n(sel):
        return sum(r * (m.in_features + m.out_features) for n, m in model.named_modules()
                   if n.rsplit(".", 1)[-1] in K.FAMILIES["F2"]["targets"]
                   and isinstance(m, torch.nn.Linear) and int(n.split(".layers.")[1].split(".")[0]) in sel)
    assert FT.build_iv(model, J.FSpec("F2", 1e-3), 2).n_params() == lora_n(range(4))
    assert FT.build_iv(model, J.FSpec("F2", 1e-3, lora_layers=(3,)), 2).n_params() == lora_n([3])
    lay = FT.build_iv(model, J.FSpec("layer", 1e-5, layer=3), 2)
    assert lay.n_params() == sum(p.numel() for p in get_layers(model)[3].parameters())
    full = FT.FullFT(model)
    assert full.n_params() == sum(p.numel() for p in model.parameters())
    assert FX.n_params_of(model, "qwen3b", J.FSpec("full", 1e-5)) == full.n_params()


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


def test_layer_ft_trains_only_its_layer_and_roundtrips(model, tok, rows, tmp_path):
    ex = _ex(tok, rows, 4)
    ids = ex[0][0][:, :40]
    base = _logits(model, ids)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    orig = get_layers(model)[1]
    probe_iv = FT.LayerFT(model, 1)
    with probe_iv.active():
        assert get_layers(model)[1] is probe_iv.wrap
        assert torch.equal(_logits(model, ids), base)              # step 0 is the base model
    assert get_layers(model)[1] is orig
    iv, d = FT.train_fx(model, ex, make_iv=lambda: FT.LayerFT(model, 1), seed=2, steps=5, lr=1e-3,
                        norm_every=1)
    assert d["edit_norm_trace"][0][1] == 0.0 and d["points"][5]["edit_norm"] > 0
    for k, v in model.state_dict().items():                        # the model itself untouched
        assert torch.equal(v, before[k]), k
    with iv.active():
        trained = _logits(model, ids)
    assert not torch.equal(trained, base)
    p = str(tmp_path / "layer.pt")
    FT.save_adapter(iv, p, {"x": 1})
    lo = FT.load_adapter(model, p)
    assert isinstance(lo, FT.LayerFT) and lo.layer == 1
    with lo.active():
        assert torch.equal(_logits(model, ids), trained)
    assert torch.equal(_logits(model, ids), base)


def test_full_ft_trains_every_weight(tok, rows):
    m = _make_model(tok)
    ex = _ex(tok, rows, 3)
    w0 = [p.clone() for p in m.parameters()]
    iv, d = FT.train_fx(m, ex, make_iv=lambda: FT.FullFT(m), seed=1, steps=3, lr=1e-3,
                        grad_ckpt=True)
    assert d["n_params"] == sum(p.numel() for p in m.parameters())
    assert all(not torch.equal(a, b) for a, b in zip(w0, m.parameters()) if a.ndim == 2)
    assert d["points"][3]["edit_norm"] > 0 and not any(p.requires_grad for p in m.parameters())


# --------------------------------------------------------------------- jobs, keys, dirs
def test_keys_cells_and_seeds():
    for st in J.STUDIES:
        js = J.jobs(st)
        keys = [j.key for j in js]
        assert len(keys) == len(set(keys))
        assert all(k.startswith("fx__") for j, k in zip(js, keys) if isinstance(j, J.FTrain))
        assert all(k[:4] in ("fxA_", "fxV_", "fxT_") for j, k in zip(js, keys)
                   if isinstance(j, J.FEval))
        assert {j.train.seed for j in js if isinstance(j, J.FEval) and j.train} == {700, 701}
    s4 = J.jobs("s4")
    assert sum(isinstance(j, J.FTrain) for j in s4) == (4 * 7 + 2 * 6) * 2
    assert {j.part for j in s4 if isinstance(j, J.FEval) and j.train} == {"T"}
    assert {j.part for j in J.jobs("s5") if isinstance(j, J.FEval) and j.train} == {"V", "T"}
    diag = [j for j in J.jobs("diag") if isinstance(j, J.FEval) and j.train]
    assert {j.at for j in diag} == set(J.DIAG_CKPTS)
    loci = {(c.model, c.spec.layer) for c in J.cells("s5") if c.level == "locus"}
    assert loci == {("qwen3b", 22), ("qwen3b", 28), ("qwen3b", 35),
                    ("sc2_3b", 22), ("sc2_3b", 28), ("sc2_3b", 29)}
    b8 = [c for c in J.cells("s5") if c.level == "batch" and c.spec.bs == 8]
    assert {c.spec.steps for c in b8} == {25}
    assert all(abs(c.spec.lr / (c.lr_ref * np.sqrt(8)) - 1) < 1e-5 for c in b8)
    assert J.read_layer("qwen1p5b") == 19                           # hidden 20 = round(.72 x 28)
    assert J.parse_seeds("700,701,702") == (700, 701, 702) and J.parse_seeds("702") == (702,)
    with pytest.raises(SystemExit):
        J.parse_seeds("700,703")
    # a training shared by two studies has one key
    assert J.FTrain("qwen3b", J.cells("s4")[1].spec, 700).key in {j.key for j in J.jobs("s5")}


@pytest.mark.parametrize("name", list(FR.FORBIDDEN) + ["RUNS_CONFIRM"])
def test_output_dir_refusal(name, tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", K.OUT)
    monkeypatch.setenv("ACTREG2_OUT", str(tmp_path / name))
    with pytest.raises(SystemExit):
        FR.resolve_out()


def test_output_dir_default_and_locus_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", K.OUT)
    monkeypatch.delenv("ACTREG2_OUT", raising=False)
    assert FR.resolve_out() == os.path.abspath(FR.DEFAULT_OUT)
    with pytest.raises(SystemExit):
        FR.resolve_out(os.path.join(K.REPO, os.pardir, "actreg_rr_locus", "runs_factors"))
    assert FR.resolve_out(str(tmp_path / "runs_factors")) == str(tmp_path / "runs_factors")


def test_write_new_never_overwrites(tmp_path):
    p = str(tmp_path / "a.json")
    FR.write_new(p, {"a": 1})
    with pytest.raises(FileExistsError):
        FR.write_new(p, {"a": 2})
    assert json.load(open(p)) == {"a": 1}


# --------------------------------------------------------------------- runner end to end
def _tiny_cells(study):
    if study == "fullft":
        return [J.Cell("fullft", "full", "full", "qwen1p5b", J.FSpec("full", 1e-4)),
                J.Cell("fullft", "F1", "f1", "qwen1p5b", J.FSpec("F1", 1e-3, layer=1))]
    return [J.Cell(study, "F1", "a", "qwen3b", J.FSpec("F1", 1e-3, layer=2)),
            J.Cell(study, "F2", "b", "qwen3b", J.FSpec("F2", 3e-4, lora_layers=(1,))),
            J.Cell(study, "layer", "c", "qwen3b", J.FSpec("layer", 1e-4, layer=3)),
            J.Cell(study, "batch", "d", "qwen3b", J.FSpec("F1", 2e-3, layer=1, bs=2, steps=2)),
            J.Cell(study, "F1_800", "e", "qwen3b",
                   J.FSpec("F1", 1e-3, layer=2, steps=4, ckpts=(2, 4)))]


def _tiny_env(tmp_path, monkeypatch, tok, model, probe):
    out = tmp_path / "runs_factors"
    monkeypatch.setenv("ACTREG2_OUT", str(out))
    monkeypatch.setattr(K, "OUT", str(out))
    monkeypatch.setattr(R, "SMOKE", True)
    monkeypatch.setattr(J, "cells", _tiny_cells)
    monkeypatch.setattr(J, "read_layer", lambda m: 2)
    monkeypatch.setattr(R.Session, "loader", staticmethod(lambda m: (tok, model, probe)))
    monkeypatch.setattr(FR.FxSession, "extra_loader", staticmethod(lambda m: (tok, _make_model(tok))))
    monkeypatch.setattr(FR.FxSession, "full_loader", staticmethod(lambda m: _make_model(tok)))
    fzp = tmp_path / "frozen" / "design.json"
    fzp.parent.mkdir()
    fz = {"F2": {"lambda": 0.3, "lr": 3e-4, "loss_scale": 1.0, "grad_ckpt": False}}
    fzp.write_text(json.dumps(fz))
    monkeypatch.setattr(D, "FROZEN", str(fzp))
    return out, fz


def test_runner_logs_resumes_and_gates(tmp_path, monkeypatch, tok, model, probe):
    out, _ = _tiny_env(tmp_path, monkeypatch, tok, model, probe)
    res = FX.main(["--study", "s5", "--seeds", "700"])
    js = J.jobs("s5", (700,))
    assert res["remaining"] == 0 and res["done"] == len(js) == 2 + 5 + 4 * 2 * 2 + 2 * 2 * 2
    st = FR.status("s5", (700,))
    assert st["done"] == st["jobs"] and st["remaining"] == 0
    # resume: nothing is repeated
    res2 = FX.main(["--study", "s5", "--seeds", "700"])
    assert res2["done"] == 0 and res2["skipped"] == len(js)
    # log: opens with command, commit, env; one line per unit; END with the exit code
    logs = sorted(os.listdir(out / "logs"))
    assert len(logs) == 2
    text = (out / "logs" / logs[0]).read_text(encoding="utf-8").splitlines()
    assert "START command:" in text[0] and "actreg2.factors" in text[0]
    assert "commit:" in text[1] and '"torch"' in text[2] and '"transformers"' in text[2]
    assert sum(" TRAIN fx__" in l for l in text) == 5
    assert sum(" EVAL fx" in l for l in text) == len(js) - 5
    assert "END exit=0" in text[-1]
    led = [json.loads(l) for l in open(out / "ledger.jsonl")]
    assert {r["kind"] for r in led} == {"fx_train", "fx_eval"}
    # per task: gen, pass, joint, mean_red, prompt; diagnostics in the sidecar
    t = J.FTrain("qwen3b", _tiny_cells("s5")[4].spec, 700)
    cell = json.load(open(FR.cell_path(J.FEval("qwen3b", t, "directive", "V", 2))))
    r0 = cell["recs"][0]
    assert {"gen", "test_pass", "joint", "mean_red", "prompt", "prompt_name"} <= set(r0)
    assert r0["prompt_name"] == "directive" and cell["meta"]["at"] == 2
    side = json.load(open(FR.sidecar(t)))
    assert set(side["ckpt_sha256"]) == {"2", "4"} and side["diag"]["steps"] == 4
    assert "edit_out_norm_tgt" in side["diag"]["points"]["2"]
    side_b = json.load(open(FR.sidecar(J.FTrain("qwen3b", _tiny_cells("s5")[3].spec, 700))))
    assert side_b["diag"]["bs"] == 2 and side_b["diag"]["examples_seen"] == 4
    # a finished job missing from the ledger is recovered, not rerun
    lines = open(out / "ledger.jsonl").read().splitlines()
    open(out / "ledger.jsonl", "w").write("\n".join(lines[1:]) + "\n")
    assert FR.recover_ledger(js, FR._NoLog()) == 1

    # the full fine-tuning arm refuses without a passing gate record, then runs with one
    with pytest.raises(SystemExit):
        FX.main(["--study", "fullft", "--seeds", "700"])
    os.makedirs(out / "fullft_gate")
    (out / "fullft_gate" / "gate_1.json").write_text(json.dumps({"fits": True, "base_reproduces": True}))
    res3 = FX.main(["--study", "fullft", "--seeds", "700"])
    assert res3["remaining"] == 0
    tf = J.FTrain("qwen1p5b", J.FSpec("full", 1e-4), 700)
    sf = json.load(open(FR.sidecar(tf)))
    assert sf["weights_kept"] is False and len(sf["cells"]) == 4
    assert all(os.path.exists(p) for p in sf["cells"])
    assert not os.path.exists(FR.adapter_path(tf))
    assert "END exit=" in (out / "logs" / sorted(os.listdir(out / "logs"))[-1]).read_text().splitlines()[-1]


def test_dry_run_reports_studies_and_third_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", str(tmp_path / "runs_factors"))
    res = FX.dry_run(["s4", "s5"], J.SEEDS_DEFAULT, {}, params=False)
    s4 = res["studies"]["s4"]
    assert s4["train"] == 80 and s4["gpu_hours"] > 0
    assert s4["with_third_seed"]["train"] == 120
    assert set(res["studies"]["s5"]["by_level"]) == {"ref", "batch", "locus", "lora_locus",
                                                     "fullft_layer"}
    assert res["cost_sources"]["train qwen3b|F1"] == "prior"


def test_fullft_smoke_writes_the_gate(tmp_path, monkeypatch, tok, model, probe):
    """--smoke fullft on tiny models: base cells, the reproduction checks, one full run;
    the gate record passes. An out-of-memory run writes a failing record and the arm refuses."""
    from actreg2 import factors_full as FF
    out, fz = _tiny_env(tmp_path, monkeypatch, tok, model, probe)
    monkeypatch.setattr(K, "OUT", str(out / "smoke"))
    session = FR.FxSession(fz)
    g = FF.smoke_full(session, str(out))
    assert g["fits"] and g["base_reproduces"] and g["repro_loss_maxdiff"] == 0.0
    assert g["repro_same_gens"] == g["repro_n"] and g["n_params"] > 0
    assert FF.require_gate(str(out))["fits"]
    t = J.FTrain(J.FULL_MODEL, J.FSpec("full", g["lr"]), 700)
    assert FR.done(t) and FR.done(J.FEval(t.model, t, "directive", "T"))

    def oom(m):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    monkeypatch.setattr(FR.FxSession, "full_loader", staticmethod(oom))
    monkeypatch.setattr(K, "OUT", str(out / "smoke2"))
    g2 = FF.smoke_full(FR.FxSession(fz), str(out))
    assert not g2["fits"] and "out of memory" in g2["error"]
    with pytest.raises(SystemExit, match="does not pass its gate"):
        FF.require_gate(str(out))


def test_params_to_casts_parameters_but_not_buffers(tok):
    """Regression (1.5B gate, 2026-10-30): model.half() also cast the rotary inv_freq
    buffer, which an fp16 load keeps in fp32, and changed 6 of 36 generations."""
    m = _make_model(tok)
    bufs = {n: b.dtype for n, b in m.named_buffers()}
    assert any("inv_freq" in n for n in bufs)
    FT.params_to(m, torch.float16)
    assert all(p.dtype == torch.float16 for p in m.parameters())
    assert {n: b.dtype for n, b in m.named_buffers()} == bufs
