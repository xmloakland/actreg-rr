"""CPU tests for the exploratory follow-up queue (actreg2.nextexp)."""
import json
import os

import numpy as np
import pytest
import torch

from actreg2 import config as K
from actreg2 import design as D
from actreg2 import nextexp as NX
from actreg2 import run as R
from actreg2 import trainer as T
from actreg2.analysis import parse_arm
from actreg2.families import Intervention, LoRALinear
from actreg2.modeling import get_layers


def _ids(tok):
    return tok("class A:\n    def f(self):\n        return self.x\n", return_tensors="pt")["input_ids"]


def _perturb(iv, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in iv.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g).to(p.device))


def _hs(model, ids):
    """Per-layer outputs [embeddings, out(layer 0), ..., out(layer n-1)] as the NEXT module
    sees them. Captured by hooks registered last (so after any intervention hook); the
    model's own output_hidden_states records a layer's output before forward hooks run."""
    layers = get_layers(model)
    cap = {}
    hs = [layers[0].register_forward_pre_hook(
        lambda m, a, kw: cap.__setitem__(-1, (kw.get("hidden_states", a[0] if a else None)).clone()),
        with_kwargs=True)]
    for i, l in enumerate(layers):
        hs.append(l.register_forward_hook(
            lambda m, a, o, i=i: cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o).clone())))
    try:
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        for h in hs:
            h.remove()
    return [cap[i] for i in range(-1, len(layers))]


# --------------------------------------------------------------------- interventions
def test_default_locus_is_the_confirmatory_intervention(model, tok, probe, rows):
    LI = NX._intervention_classes()
    a = LI(model, "F2", probe.layer, seed=4)
    b = Intervention(model, "F2", probe.layer, seed=4)
    assert a.lora.keys() == b.lora.keys() and torch.equal(a.flat(), b.flat())
    ex, _ = T.build_examples(tok, rows[:4], model.device)
    g = np.linspace(0.2, 0.8, 4)
    spec = NX.Spec("F1", "probe", 3.0, 1e-3, edit_layer=probe.layer)
    x, _ = T.train_one(model, ex, g, probe, family="F1", objective="probe", lam=3.0, seed=7,
                       steps=6)
    y, _ = T.train_one(model, ex, g, probe, family="F1", objective="probe", lam=3.0, seed=7,
                       steps=6, make_iv=lambda: NX.make_intervention(model, spec, probe.layer))
    assert torch.equal(x.flat(), y.flat())         # F1@L* reproduces the core F1 bit for bit


def test_non_default_layer_edit_only_changes_that_layer(model, tok, probe):
    ids = _ids(tok)
    base = _hs(model, ids)
    edit = 1
    assert edit < probe.layer
    iv = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=edit),
                              probe.layer, seed=0)
    _perturb(iv)
    layers = get_layers(model)
    n0 = [len(l._forward_hooks) for l in layers]       # transformers may own hooks too
    with iv.active():
        hooked = [i for i, l in enumerate(layers) if len(l._forward_hooks) > n0[i]]
        assert hooked == sorted({edit, probe.layer})
        hs = _hs(model, ids)
        # hs[i] is the input of layer i: everything up to and including the edit layer's
        # input is the base model's; the edit layer's output is changed
        for i in range(edit + 1):
            assert torch.equal(hs[i], base[i]), i
        assert not torch.allclose(hs[edit + 1], base[edit + 1])
        # the stash is the read (probe) layer's stream, downstream of the edit
        assert torch.allclose(iv.stash["h"], hs[probe.layer + 1].float())
    assert [len(l._forward_hooks) for l in layers] == n0
    # an edit AFTER the read layer leaves the read stream at its base value
    iv2 = NX.make_intervention(model, NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=3),
                               probe.layer, seed=0)
    _perturb(iv2)
    with iv2.active():
        hs2 = _hs(model, ids)
        assert torch.allclose(iv2.stash["h"], base[probe.layer + 1].float())
        assert torch.equal(hs2[3], base[3])
    with pytest.raises(ValueError):                # L_align would get no gradient
        NX.make_intervention(model, NX.Spec("F1", "probe", 3.0, 1e-3, edit_layer=3), probe.layer)


def test_restricted_lora_attaches_only_to_chosen_layers(model, tok, probe):
    ids = _ids(tok)
    base = _hs(model, ids)
    before = {n: m for n, m in model.named_modules()}
    iv = NX.make_intervention(model, NX.Spec("F2", "task", 0.0, 3e-4, lora_layers=(1, 3)),
                              probe.layer, seed=0)
    assert len(iv.lora) == 7 * 2
    assert {int(NX._LAYER_RE.search(n).group(1)) for n in iv.lora} == {1, 3}
    d, inter = model.config.hidden_size, model.config.intermediate_size
    kv = model.config.num_key_value_heads * (d // model.config.num_attention_heads)
    assert iv.n_params() == 2 * 8 * ((d + d) * 2 + (d + kv) * 2 + (d + inter) * 3)
    _perturb(iv)
    with iv.active():
        wrapped = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
        assert {int(NX._LAYER_RE.search(n).group(1)) for n in wrapped} == {1, 3}
        hs = _hs(model, ids)
        assert torch.equal(hs[0], base[0]) and torch.equal(hs[1], base[1])   # layer 0 untouched
        assert not torch.allclose(hs[2], base[2])
        assert iv.stash["h"].shape[-1] == d
    after = {n: m for n, m in model.named_modules()}
    assert before.keys() == after.keys() and all(before[n] is after[n] for n in before)
    with pytest.raises(ValueError):
        NX.make_intervention(model, NX.Spec("F2", "task", 0.0, 3e-4, lora_layers=(9,)), probe.layer)


def test_locus_probe_training_and_roundtrip(model, tok, probe, rows, tmp_path):
    ex, _ = T.build_examples(tok, rows[:4], model.device)
    ones = np.ones(4)
    out = {}
    for name, spec in (("task", NX.Spec("F1", "task", 0.0, 1e-2, edit_layer=1)),
                       ("probe", NX.Spec("F1", "probe", 10.0, 1e-2, edit_layer=1)),
                       ("sub", NX.Spec("F2", "task", 0.0, 1e-2, lora_layers=(1,)))):
        iv, d = T.train_one(model, ex, ones, probe, family=spec.family, objective=spec.objective,
                            lam=spec.lam, seed=3, steps=8, lr=spec.lr,
                            make_iv=lambda s=spec: NX.make_intervention(model, s, probe.layer))
        out[name] = iv
        path = str(tmp_path / (name + ".pt"))
        NX.save_iv(iv, path, {"k": name})
        iv2 = NX.load_iv(model, path)
        assert torch.equal(iv.flat(), iv2.flat()) and iv2.meta == {"k": name}
        assert iv2.edit_layer == iv.edit_layer and iv2.lora_layers == iv.lora_layers
        with iv.active():
            a = model(input_ids=_ids(tok)).logits
        with iv2.active():
            b = model(input_ids=_ids(tok)).logits
        assert torch.equal(a, b)
    assert not torch.equal(out["task"].flat(), out["probe"].flat())   # L_align reached layer 1


# --------------------------------------------------------------------- keys and counts
def test_keys_are_unique_and_disjoint_from_existing_families():
    js = NX.jobs()
    keys = [j.key for j in js]
    assert len(keys) == len(set(keys))
    fz = {"n_confirm": 60, "F2": {"lambda": 0.3, "lr": 3e-4},
          "rq3": {m: {"lambda": 1.0} for m in ("qwen7b", "sc2_3b", "granite3b")}}
    core = set()
    for b in "1234":
        core |= {j.key for j in D.block_jobs(b, fz)}
    for it in ("sd", "f2feas"):
        core |= {j.key for j in D.pilot_jobs(it)}
    core_arms = {j.arm for b in "1234" for j in D.block_jobs(b, fz) if isinstance(j, D.Eval)}
    assert not core & set(keys)
    for j in js:
        if isinstance(j, NX.XTrain):
            assert j.key.startswith("nx__") and parse_arm(j.key) is None
            assert j.key not in core_arms and j.seed in NX.seeds_of(NX.priority_of(j))
            assert j.seed in (range(200, 212) if NX.priority_of(j) <= 3 else range(300, 305))
        else:
            assert j.key.startswith("nxbench__")
    assert set(NX.SEEDS).isdisjoint(set().union(*map(set, K.SEEDS.values())))
    # locus / subset / corpus / lr all enter the key
    t = lambda **kw: NX.XTrain("qwen3b", NX.Spec(**{"family": "F1", "objective": "task",
                                                    "lam": 0.0, "lr": 1e-3, "edit_layer": 25,
                                                    **kw}), 200).key
    assert len({t(), t(edit_layer=5), t(lr=3e-4), t(corpus="real")}) == 4
    s = lambda lays: NX.XTrain("qwen3b", NX.Spec("F2", "task", 0.0, 3e-4, lora_layers=lays), 200).key
    assert len({s(None), s((25,)), s((5,)), s(tuple(range(20, 31)))}) == 4
    assert "F2@20-30" in s(tuple(range(20, 31)))


def test_dry_run_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "OUT", str(tmp_path / "nx"))
    dr = NX.dry_run(None)
    assert (dr["1"]["train"], dr["1"]["eval"]) == (6 * 12, 6 * 24 + 2)  # D4 added 2026-10-06
    assert (dr["2"]["train"], dr["2"]["eval"]) == (8 * 12, 8 * 24)  # R1f-R4f added 2026-10-07
    assert (dr["3"]["train"], dr["3"]["eval"]) == (10 * 12, 10 * 24)
    p13 = {k: sum(dr[p][k] for p in "123") for k in ("train", "eval")}
    assert p13 == {"train": 288, "eval": 578}            # D4 2026-10-06, R1f-R4f 2026-10-07
    assert 20 < sum(dr[p]["gpu_hours"] for p in "123") < 40
    assert dr["total"]["train"] == sum(dr[p]["train"] for p in "12345")
    assert dr["1"]["remaining"] == {k: dr["1"][k] for k in ("train", "eval", "gpu_hours")}
    assert set(NX.dry_run(None, 2)) == {"2", "total"}
    # priority 1 comes first in the queue and is seed-major
    js = NX.jobs()
    pri = [NX.priority_of(j) for j in js]
    assert pri == sorted(pri)
    p1 = [j.seed for j in js if isinstance(j, NX.XTrain) and NX.priority_of(j) == 1]
    assert p1 == sorted(p1)


def test_output_dir_guard(monkeypatch, tmp_path):
    monkeypatch.setenv("ACTREG2_OUT", str(tmp_path / "runs"))
    with pytest.raises(SystemExit):
        NX.resolve_out()
    monkeypatch.setenv("ACTREG2_OUT", str(tmp_path / "runs_next"))
    monkeypatch.setattr(K, "OUT", K.OUT)
    assert NX.resolve_out() == str(tmp_path / "runs_next")


# --------------------------------------------------------------------- real corpus
def test_real_corpus_loader_and_contamination_filter(tmp_path):
    import pandas as pd
    task_src = "class Clinic:\n    def __init__(self):\n        self.a = 1\n        self.b = []\n\n" \
               "    def add(self, x):\n        self.b.append(x)\n        return len(self.b)\n"
    renamed = task_src.replace("Clinic", "Hospital").replace("self.a = 1", "self.a = 2")
    tasks = [{"name": "t_clinic", "source": task_src},
             {"name": "t_other", "source": "class Garage:\n    pass\n"}]
    df = pd.DataFrame({
        "pair_id": ["exact", "cls", "jac", "clean"],
        "before_code": [task_src + "\n\n", "class Garage:\n    def f(self):\n        return 3\n",
                        renamed, "class Ledger:\n    def total(self, xs):\n        return sum(xs)\n"],
        "after_code": ["x = 1\n"] * 4,
        "meta": [json.dumps({"class_name": c}) for c in ("Clinic", "Garage", "Hospital", "Ledger")]})
    p = tmp_path / "toy.parquet"
    df.to_parquet(p)
    rows = NX.load_real_corpus(str(p))
    assert [r["pair_id"] for r in rows] == ["exact", "cls", "jac", "clean"]
    assert rows[3]["class_name"] == "Ledger" and rows[0]["after_code"] == "x = 1\n"
    res = NX.contamination(rows, tasks)
    assert res["excluded_ids"] == ["exact", "cls", "jac"]
    why = {e["pair_id"]: {w.split(":")[0] for h in e["hits"] for w in h["why"]}
           for e in res["excluded"]}
    assert "exact" in why["exact"] and why["cls"] == {"class"} and why["jac"] == {"jaccard"}
    assert res["excluded_by_reason"] == {"exact": 1, "class": 2, "jaccard": 2}
    assert "Ledger" not in json.dumps(res["excluded"])
    md = NX.contamination_md(res)
    assert "excluded: **3**" in md


def test_vendored_real_corpus_is_hash_checked_and_screened():
    rows = NX.load_real_corpus()                       # verifies PROVENANCE_NEXT.json
    assert len(rows) == 170 and all(r["before_code"] and r["after_code"] for r in rows)
    from actreg2 import bench
    res = NX.contamination(rows, bench.load_tasks())
    assert res["n_pairs"] == 170 and res["n_tasks"] == 66
    assert res["n_excluded"] == len(res["excluded_ids"])
    # the confirmatory asset check is untouched by the new asset
    assert "real/corpus_real_170pairs.parquet" not in json.load(
        open(os.path.join(K.ASSETS, "PROVENANCE.json")))


# --------------------------------------------------------------------- runner (smoke)
def _tiny_cells():
    return [
        NX.Cell("BASE", 1, None, "base"),
        NX.Cell("A", 1, NX.Spec("F1", "task", 0.0, 1e-3, edit_layer=1), "F1@1 task"),
        NX.Cell("B", 1, NX.Spec("F1", "probe", 3.0, 1e-3, edit_layer=1), "F1@1 probe"),
        NX.Cell("C", 1, NX.Spec("F2", "task", 0.0, 3e-4, lora_layers=(1,)), "LoRA@1 task"),
        NX.Cell("RR", 2, NX.Spec("F1", "probe", 3.0, 1e-3, edit_layer=2, corpus="real"), "real"),
        NX.Cell("RF", 2, NX.Spec("F2", "task", 0.0, 3e-4, corpus="real"), "real F2"),
    ]


def test_runner_trains_evaluates_and_skips_finished_jobs(tmp_path, monkeypatch, tok, model, probe):
    out = tmp_path / "runs_next"
    monkeypatch.setenv("ACTREG2_OUT", str(out))
    monkeypatch.setattr(K, "OUT", str(out))
    monkeypatch.setattr(R, "SMOKE", True)
    monkeypatch.setattr(NX, "SEEDS", [200])
    monkeypatch.setattr(NX, "all_cells", _tiny_cells)
    monkeypatch.setattr(NX, "SMOKE_REAL", 3)
    monkeypatch.setattr(R.Session, "loader", staticmethod(lambda m: (tok, model, probe)))
    fzp = tmp_path / "frozen" / "design.json"
    fzp.parent.mkdir()
    fz = {"n_confirm": 2, "F2": {"lambda": 0.3, "lr": 3e-4, "loss_scale": 1.0, "grad_ckpt": False}}
    fzp.write_text(json.dumps(fz))
    monkeypatch.setattr(D, "FROZEN", str(fzp))

    NX.main(["--priority", "1"])
    st = NX.status(fz)
    assert st["1"]["done"] == st["1"]["jobs"] == 2 + 3 * 3 and st["2"]["done"] == 0
    NX.main([])                                         # priority 2 (real corpus) as well
    st = NX.status(fz)
    assert all(v["done"] == v["jobs"] for v in st.values()), st

    # rerun: nothing to do
    res = NX.execute(NX.jobs(), NX.NextSession(fz))
    assert res["done"] == 0 and res["skipped"] == len(NX.jobs()) and res["remaining"] == 0

    side = json.load(open(NX.sidecar(NX.XTrain("qwen3b", _tiny_cells()[2].spec, 200, "B"))))
    assert side["exploratory"] and side["edit_layer"] == 1 and side["read_layer"] == probe.layer
    assert side["tau"] is not None and side["achieved_gate"] is not None
    g = json.load(open(os.path.join(str(out), "qwen3b", "gate_real.json")))
    assert g["n"] == 3 and "passes_guard_with_frozen_tau" in g
    assert abs(g["achieved_mean_used"] - K.GATE_TARGETS["sel"]) <= K.GATE_TOL
    assert os.path.exists(os.path.join(str(out), "qwen3b", "real_corpus_contamination.json"))
    led = [json.loads(l) for l in open(os.path.join(str(out), "ledger.jsonl"))]
    assert {r["kind"] for r in led} == {"nx_train", "nx_eval"}

    # an excluded (non-finite) training is terminal and its evals are skipped
    t = NX.XTrain("qwen3b", _tiny_cells()[1].spec, 200, "A")
    NX._exclude(t, "boom")
    assert NX.is_excluded(t) and NX.is_excluded(NX.XEval("qwen3b", t.key, "neutral", t.spec, "A"))

    # report: tables and paired contrasts over the one seed (n=1 -> no CI)
    monkeypatch.setattr(NX, "CONTRASTS", [(1, "B - A", "B", "A", "paired"),
                                          (1, "A - core", "A", ("core", "F1", 1e-3), "welch")])
    rep = NX.report(fz, core_out=None, allow_smoke=True)
    cells = {c["cell"]: c for c in rep["cells"]}
    assert cells["A"]["n_neutral"] == 1 and cells["BASE"]["n_neutral"] == 1
    assert cells["A"]["excluded"] == 1
    assert rep["contrasts"][0]["n"] == 1 and "skipped" in rep["contrasts"][2]
    md = open(os.path.join(str(out), "NEXT_RESULTS.md"), encoding="utf-8").read()
    assert "EXPLORATORY" in md and "| 1 | A |" in md and "gate: frozen tau" in md
    with pytest.raises(SystemExit):                     # smoke cells refused by default
        NX.report(fz, core_out=None)


def test_paired_and_welch_intervals():
    a = {1: 0.5, 2: 0.6, 3: 0.7}
    b = {1: 0.4, 2: 0.4, 3: 0.4, 4: 0.9}
    p = NX._ci_paired(a, b)
    assert p["n"] == 3 and p["mean"] == pytest.approx(0.2) and p["lo"] < 0.2 < p["hi"]
    w = NX._ci_welch(a, b)
    assert w["mean"] == pytest.approx(0.6 - 0.525)
